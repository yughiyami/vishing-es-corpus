"""Seeded ASR-like word-error injection at a controlled target WER (standard library only).

A document is a list of ``(speaker, tokens)`` turns. For a target WER ``w`` and a document of N reference words
exactly ``round(w * N)`` word errors are injected, split into substitutions / deletions / insertions by ``mix``
(default 60 / 25 / 15 percent, a typical ASR error profile; stated in BASELINES.md as an assumption).

* substitutions replace a word by a different word drawn from a corpus vocabulary (frequency weighted);
* deletions drop a word;
* insertions add a vocabulary word at a gap that is not next to a deleted word and that differs from its
  neighbours, so the Levenshtein WER of the output equals the injected WER up to rare accidental alignments.
"""

import bisect
import hashlib
import itertools
import random

DEFAULT_MIX = (0.6, 0.25, 0.15)


# ------------------------------------------------------------------ measurement

def edit_distance(ref, hyp):
    """Word-level Levenshtein distance (substitution, deletion, insertion all cost 1)."""
    if not ref:
        return len(hyp)
    if not hyp:
        return len(ref)
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if r == h else 1))
        prev = cur
    return prev[-1]


def wer(ref, hyp):
    return edit_distance(ref, hyp) / float(len(ref)) if ref else 0.0


# ------------------------------------------------------------------ allocation and sampling

def allocate_errors(n_words, target_wer, mix=DEFAULT_MIX):
    """(substitutions, deletions, insertions) summing to round(target_wer * n_words) (largest remainder)."""
    if len(mix) != 3 or abs(sum(mix) - 1.0) > 1e-9 or min(mix) < 0:
        raise ValueError("mix must be three non-negative shares summing to 1, got %r" % (mix,))
    total = int(round(target_wer * n_words))
    raw = [total * m for m in mix]
    base = [int(x) for x in raw]
    left = total - sum(base)
    order = sorted(range(3), key=lambda k: (-(raw[k] - base[k]), k))
    for k in order[:left]:
        base[k] += 1
    s, d, i = base
    if s + d > n_words:                       # cannot substitute/delete more words than exist
        spill = s + d - n_words
        take = min(spill, d)
        d -= take
        i += take
        spill -= take
        s -= spill
        i += spill
    return s, d, i


class VocabSampler:
    """Frequency-weighted word sampler over a vocabulary (mapping word -> count)."""

    def __init__(self, counts):
        items = sorted((w, c) for w, c in dict(counts).items() if c > 0)
        if not items:
            raise ValueError("empty vocabulary")
        self.words = [w for w, _ in items]
        self.cum = list(itertools.accumulate(c for _, c in items))

    def _draw(self, rng):
        pick = rng.random() * self.cum[-1]
        return self.words[min(bisect.bisect_right(self.cum, pick), len(self.words) - 1)]

    def sample(self, rng, exclude=None):
        if exclude is None:
            banned = ()
        elif isinstance(exclude, str):
            banned = (exclude,)
        else:
            banned = tuple(exclude)
        for _ in range(30):
            w = self._draw(rng)
            if w not in banned:
                return w
        for w in self.words:
            if w not in banned:
                return w
        return self.words[0]


# ------------------------------------------------------------------ corruption

def corrupt_doc(doc, target_wer, sampler, rng, mix=DEFAULT_MIX):
    """Return (corrupted_doc, counts). ``counts`` = {"N", "S", "D", "I"}. The input is not modified."""
    flat = []                                  # (turn index, word)
    for t, (_sp, toks) in enumerate(doc):
        flat.extend((t, w) for w in toks)
    n = len(flat)
    if n == 0 or target_wer <= 0:
        return [(s, list(t)) for s, t in doc], {"N": n, "S": 0, "D": 0, "I": 0}
    s, d, i = allocate_errors(n, target_wer, mix)
    chosen = rng.sample(range(n), s + d)
    subs, dels = set(chosen[:s]), set(chosen[s:])
    allowed = [g for g in range(n + 1) if (g - 1) not in dels and g not in dels]
    if not allowed:
        allowed = list(range(n + 1))
    ins_at = {}
    for _ in range(i):
        g = rng.choice(allowed)
        ins_at.setdefault(g, 0)
        ins_at[g] += 1
    out = [(sp, []) for sp, _ in doc]
    for pos in range(n + 1):
        t_prev = flat[pos - 1][0] if pos > 0 else (flat[0][0] if n else 0)
        t_here = flat[pos][0] if pos < n else flat[-1][0]
        for _k in range(ins_at.get(pos, 0)):
            left = flat[pos - 1][1] if pos > 0 else None
            right = flat[pos][1] if pos < n else None
            word = sampler.sample(rng, exclude=[x for x in (left, right) if x is not None])
            out[t_prev if pos > 0 else t_here][1].append(word)
        if pos < n:
            t, w = flat[pos]
            if pos in dels:
                continue
            out[t][1].append(sampler.sample(rng, exclude=w) if pos in subs else w)
    return out, {"N": n, "S": s, "D": d, "I": i}


def _doc_rng(seed, target_wer, key):
    raw = ("%s|%.4f|%s" % (seed, target_wer, key)).encode("utf-8")
    return random.Random(int(hashlib.sha256(raw).hexdigest()[:16], 16))


def corrupt_docs(docs, target_wer, sampler, seed, keys, mix=DEFAULT_MIX):
    """Corrupt every doc with its own RNG derived from (seed, target_wer, key): a document's corruption does not
    depend on the other documents, nor on the order. Returns [(doc, counts)]."""
    return [corrupt_doc(d, target_wer, sampler, _doc_rng(seed, target_wer, k), mix) for d, k in zip(docs, keys)]


def summarise_counts(counts_list):
    tot = {"N": 0, "S": 0, "D": 0, "I": 0}
    for c in counts_list:
        for k in tot:
            tot[k] += c[k]
    tot["injected_wer"] = (tot["S"] + tot["D"] + tot["I"]) / float(tot["N"]) if tot["N"] else 0.0
    return tot
