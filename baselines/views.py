"""Dialogue views for shortcut probes and early detection (standard library only).

A document is a list of ``(speaker, tokens)`` turns, tokens being accent-folded lower-case words
(``corpus.checks.normalise_tokens``), i.e. an ASR-like transcript without case or punctuation.
"""

import math
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from corpus import checks  # noqa: E402

VIEWS = ("full", "first_turn", "first_caller_turn", "callee_only", "caller_only", "masked")

_NUMBER_WORDS = set("""cero uno dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce quince
dieciseis diecisiete dieciocho diecinueve veinte treinta cuarenta cincuenta sesenta setenta ochenta noventa cien
ciento doscientos doscientas trescientos trescientas cuatrocientos cuatrocientas quinientos quinientas seiscientos
seiscientas setecientos setecientas ochocientos ochocientas novecientos novecientas mil millon millones""".split())
_VEINTI = re.compile(r"^veinti[a-z]+$")


def doc_from_record(rec):
    return [(t["speaker"], checks.normalise_tokens(t["text"])) for t in rec["turns"]]


def doc_text(doc):
    return " ".join(" ".join(toks) for _sp, toks in doc if toks)


def prefix(doc, fraction):
    """First ceil(fraction * n_turns) turns (at least one)."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1], got %r" % (fraction,))
    k = max(1, int(math.ceil(fraction * len(doc) - 1e-9)))
    return doc[:k]


def is_number_token(tok):
    return tok.isdigit() or tok in _NUMBER_WORDS or bool(_VEINTI.match(tok))


class Masker:
    """Replaces numbers (digits and spelled-out number words) by ``num``, person names by ``nombre`` and
    organisation names (matched as whole phrases, so ordinary words such as "banco" survive) by ``org``.

    Person names are matched token by token against the fictional-name pools, so a few ordinary words that
    double as given names (e.g. "rosa", "luz") are masked too; this is a conservative over-mask."""

    def __init__(self, person_tokens=(), phrases=()):
        self.person = {t for p in person_tokens for t in checks.normalise_tokens(p)}
        self.phrases = sorted({tuple(checks.normalise_tokens(p)) for p in phrases if checks.normalise_tokens(p)},
                              key=lambda p: (-len(p), p))

    @classmethod
    def from_taxonomy(cls, tax):
        ent = tax["fictional_entities"]
        people = list(ent.get("first_names_f", [])) + list(ent.get("first_names_m", [])) + list(ent.get("surnames", []))
        orgs = []
        for pool in (ent.get("orgs") or {}).values():
            orgs.extend(pool)
        return cls(people, orgs)

    def mask_tokens(self, tokens):
        out, i = [], 0
        while i < len(tokens):
            for ph in self.phrases:
                if tuple(tokens[i:i + len(ph)]) == ph:
                    out.append("org")
                    i += len(ph)
                    break
            else:
                tok = tokens[i]
                if is_number_token(tok):
                    if not out or out[-1] != "num":
                        out.append("num")
                elif tok in self.person:
                    out.append("nombre")
                else:
                    out.append(tok)
                i += 1
        return out


def apply_view(doc, view, masker=None):
    if view == "full":
        return [(s, list(t)) for s, t in doc]
    if view == "first_turn":
        return [(s, list(t)) for s, t in doc[:1]]
    if view == "first_caller_turn":
        for s, t in doc:
            if s == "caller":
                return [(s, list(t))]
        return []
    if view == "callee_only":
        return [(s, list(t)) for s, t in doc if s == "callee"]
    if view == "caller_only":
        return [(s, list(t)) for s, t in doc if s == "caller"]
    if view == "masked":
        if masker is None:
            raise ValueError("the masked view needs a Masker")
        return [(s, masker.mask_tokens(t)) for s, t in doc]
    raise ValueError("unknown view %r" % (view,))
