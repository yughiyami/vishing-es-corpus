"""Deterministic scenario sampling and leakage-safe split assignment (standard library only)."""

import hashlib
import random

from . import miniyaml

LABELS = ("fraud", "legit", "legit_hard")
SPLITS = ("train", "dev", "test")
SPLIT_TEST_FRAC = 0.25
SPLIT_DEV_FRAC = 0.25
TACTIC_COUNT_WEIGHTS = ((2, 3), (3, 5), (4, 2))
AMOUNTS_SOLES = (30, 45, 60, 80, 120, 150, 200, 250, 300, 350, 500, 800, 1200, 1500, 3000, 5000)


def load_taxonomy(path):
    return miniyaml.load(path)


# ------------------------------------------------------------------ taxonomy sanity

def check_taxonomy(tax):
    """Return a list of human-readable problems (empty list = consistent)."""
    problems = []
    for key in ("labels", "tactics", "target_data", "victim_behavior", "axes", "length_bands",
                "domains", "fictional_entities", "split_salt", "victim_behavior_weights"):
        if key not in tax:
            problems.append("missing top-level key: %s" % key)
    if problems:
        return problems
    if tuple(tax["labels"]) != LABELS:
        problems.append("labels must be exactly %s" % (LABELS,))
    if set(tax["axes"]["length_band"]) != set(tax["length_bands"]):
        problems.append("length_bands keys differ from axes.length_band")
    pool_kinds = set(tax["fictional_entities"]["orgs"]) | {"none"}
    real_targets = set(tax["target_data"]) - {"none"}
    for name, dom in tax["domains"].items():
        if dom.get("org_kind") not in pool_kinds:
            problems.append("%s: unknown org_kind %r" % (name, dom.get("org_kind")))
        for t in dom.get("typical_tactics", []):
            if t not in tax["tactics"]:
                problems.append("%s: unknown typical tactic %s" % (name, t))
        for label in LABELS:
            stories = (dom.get("scenarios") or {}).get(label) or {}
            if len(stories) < 3:
                problems.append("%s/%s: needs >= 3 scenarios for a train/dev/test split" % (name, label))
            for sid, body in stories.items():
                if label == "fraud":
                    if not isinstance(body, dict) or "text" not in body:
                        problems.append("%s/fraud/%s: needs target_data and text" % (name, sid))
                        continue
                    for t in body.get("target_data") or []:
                        if t not in real_targets:
                            problems.append("%s/fraud/%s: unknown target_data %s" % (name, sid, t))
                    if not body.get("target_data"):
                        problems.append("%s/fraud/%s: empty target_data" % (name, sid))
                elif not isinstance(body, dict) or not isinstance(body.get("text"), str):
                    problems.append("%s/%s/%s: needs a text field" % (name, label, sid))
    for label in LABELS:
        w = tax["victim_behavior_weights"].get(label) or {}
        if set(w) - set(tax["victim_behavior"]):
            problems.append("victim_behavior_weights.%s has unknown behaviours" % label)
        if sum(w.values()) <= 0:
            problems.append("victim_behavior_weights.%s sums to zero" % label)
    return problems


# ------------------------------------------------------------------ mix handling

def parse_mix(text):
    """'fraud=20,legit=20,legit_hard=20' -> {'fraud': 20, ...} (ints or floats)."""
    out = {}
    for part in text.split(","):
        if not part.strip():
            continue
        key, _, val = part.partition("=")
        key = key.strip()
        if key not in LABELS:
            raise ValueError("unknown label in mix: %r" % key)
        try:
            num = float(val)
        except ValueError as exc:
            raise ValueError("bad mix value for %s: %r" % (key, val)) from exc
        out[key] = int(num) if num == int(num) and "." not in val else num
        if out[key] < 0:
            raise ValueError("negative mix value for %s" % key)
    if not out:
        raise ValueError("empty mix")
    return {label: out.get(label, 0) for label in LABELS}


def label_sequence(mix, seed, count):
    """Deterministic, prefix-stable label order that follows the mix proportions.

    At each index the label with the largest deficit (share * (i + 1) - already emitted) is chosen,
    ties broken by a per-index seeded draw. The first N labels never depend on ``count``, so a run can
    be extended later (--resume with a larger --count) without changing earlier scenarios. Counts are
    exact whenever ``count`` is a multiple of the mix period (e.g. 60 for 20/20/20)."""
    shares = {label: float(mix.get(label, 0)) for label in LABELS}
    total = sum(shares.values())
    if total <= 0:
        raise ValueError("mix sums to zero")
    shares = {label: v / total for label, v in shares.items()}
    emitted = {label: 0 for label in LABELS}
    out = []
    for i in range(count):
        deficits = {l: shares[l] * (i + 1) - emitted[l] for l in LABELS if shares[l] > 0}
        best = max(deficits.values())
        tied = [l for l in LABELS if l in deficits and abs(deficits[l] - best) < 1e-9]
        pick = tied[0] if len(tied) == 1 else random.Random("%s:lab:%d" % (seed, i)).choice(tied)
        emitted[pick] += 1
        out.append(pick)
    return out


# ------------------------------------------------------------------ keys and split rule

def cell_key(label, domain, scenario_id, tactics, target_data):
    """Scenario cell: domain + story + tactic set + target set (order-insensitive)."""
    return "|".join([label, domain, scenario_id, ",".join(sorted(tactics)),
                     ",".join(sorted(target_data))])


def _story_hash(salt, label, domain, scenario_id):
    raw = ("%s|%s|%s|%s" % (salt, label, domain, scenario_id)).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def build_split_table(tax):
    """Map (label, domain, scenario_id) -> split.

    Stories are ranked inside each (label, domain) by a salted hash and cut by quantile, so every
    (label, domain) cell contributes stories to train, dev and test, and the table depends only on
    the frozen taxonomy (never on the run seed, the axes or the number of dialogues)."""
    salt = tax["split_salt"]
    table = {}
    for domain, dom in tax["domains"].items():
        for label in LABELS:
            sids = list(dom["scenarios"][label])
            n = len(sids)
            if n < 3:
                raise ValueError("%s/%s has %d stories; need >= 3" % (domain, label, n))
            ranked = sorted(sids, key=lambda s: _story_hash(salt, label, domain, s))
            n_test = max(1, round(n * SPLIT_TEST_FRAC))
            n_dev = max(1, round(n * SPLIT_DEV_FRAC))
            for i, sid in enumerate(ranked):
                split = "test" if i < n_test else "dev" if i < n_test + n_dev else "train"
                table[(label, domain, sid)] = split
    return table


def split_for_story(tax, label, domain, scenario_id):
    return build_split_table(tax)[(label, domain, scenario_id)]


# ------------------------------------------------------------------ sampling helpers

def _weighted_choice(rng, weights):
    items = [(k, w) for k, w in weights.items() if w > 0]
    total = sum(w for _, w in items)
    pick = rng.uniform(0, total)
    acc = 0.0
    for key, w in items:
        acc += w
        if pick <= acc:
            return key
    return items[-1][0]


def _weighted_sample_without_replacement(rng, weights, k):
    pool = dict(weights)
    chosen = []
    for _ in range(min(k, len(pool))):
        key = _weighted_choice(rng, pool)
        chosen.append(key)
        del pool[key]
    return chosen


def _cycle_pick(items, seed, tag, occurrence):
    """Round-robin over a freshly shuffled order for each full cycle (balanced and deterministic)."""
    cycle, pos = divmod(occurrence, len(items))
    order = list(items)
    random.Random("%s:%s:%d" % (seed, tag, cycle)).shuffle(order)
    return order[pos]


def _sample_entities(tax, dom, rng, caller_gender):
    ent = tax["fictional_entities"]
    callee_gender = rng.choice(("female", "male"))

    def first(g):
        return rng.choice(ent["first_names_f" if g == "female" else "first_names_m"])

    def person(g):
        return "%s %s" % (first(g), rng.choice(ent["surnames"]))

    kind = dom["org_kind"]
    orgs = ent["orgs"]
    digits = "".join(rng.choice("0123456789") for _ in range(5))
    callback = "".join(rng.choice("0123456789") for _ in range(5))
    slug = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(6))
    org_name = rng.choice(orgs[kind]) if kind != "none" else None
    other_orgs = {k: rng.choice(orgs[k]) for k in sorted(orgs) if k != "remote_app"}
    if org_name:
        other_orgs[kind] = org_name
    return {
        "caller_name": person(caller_gender),
        "callee_name": person(callee_gender),
        "callee_gender": callee_gender,
        "org_name": org_name,
        "other_orgs": other_orgs,
        "remote_app": rng.choice(orgs["remote_app"]),
        "caller_phone": ent["phone_prefix"] + digits,
        "callback_phone": ent["phone_prefix"] + callback,
        "callee_dni": ent["dni_prefix"] + "".join(rng.choice("0123456789") for _ in range(4)),
        "link": "https://%s/%s" % (ent["link_domain"], slug),
        "amount_soles": rng.choice(AMOUNTS_SOLES),
    }


CALLEE_OPENINGS = (("\u00bfAl\u00f3?", 3), ("\u00bfS\u00ed?", 2), ("\u00bfBueno?", 2), ("\u00bfDiga?", 1), ("Buenas.", 1),
                   ("\u00bfS\u00ed, d\u00edgame?", 1), ("\u00bfQui\u00e9n habla?", 1), ("\u00bfAl\u00f3, s\u00ed?", 1),
                   ("\u00bfHola?", 2), ("Hola, \u00bfqui\u00e9n es?", 1), ("S\u00ed, d\u00edgame.", 1),
                   ("\u00bfAl\u00f3? \u00bfQui\u00e9n es?", 1), ("\u00bfS\u00ed, al\u00f3?", 1), ("\u00bfCon qui\u00e9n hablo?", 1),
                   ("S\u00ed, soy {first}.", 1), ("D\u00edgame, soy {first}.", 1), ("\u00bfAl\u00f3? D\u00edgame.", 1),
                   ("\u00bfS\u00ed? \u00bfCon qui\u00e9n hablo?", 1))
CALLER_OPENINGS = {
    "formal": ("Buenas, \u00bfhablo con {title} {first} {surname}?",
               "Buenas, \u00bftengo el gusto con {title} {first} {surname}?"),
    "neutral": ("Buenas, \u00bfhablo con {first}?", "Hola, buenas, \u00bfes {first}?"),
    "informal": ("Hola, \u00bf{first}? Soy {caller_first}.", "Oye, \u00bf{first}? Soy {caller_first}, \u00bftienes un minuto?"),
}


def _sample_slang(tax, rng, formality):
    cfg = tax["slang"]
    if rng.random() >= cfg["light_probability"][formality]:
        return []
    k = 1 if rng.random() < 0.6 else min(2, cfg.get("max_markers", 2))
    return rng.sample(list(cfg["markers"]), k)


def _sample_opening(rng, speaker, formality, entities):
    first, _, surname = entities["callee_name"].partition(" ")
    if speaker == "callee":
        text = _weighted_choice(rng, {text: w for text, w in CALLEE_OPENINGS})
        return text.format(first=first)
    title = "se\u00f1ora" if entities["callee_gender"] == "female" else "se\u00f1or"
    template = rng.choice(CALLER_OPENINGS[formality])
    return template.format(title=title, first=first, surname=surname, caller_first=entities["caller_name"].split()[0])


# ------------------------------------------------------------------ main sampler

def sample_scenarios(tax, seed, count, mix=None):
    """Deterministically sample ``count`` scenarios.

    Same (taxonomy, seed, mix) -> same scenarios; the first N never depend on ``count`` (prefix-stable)."""
    mix = mix or tax["default_mix"]
    labels = label_sequence(mix, seed, count)
    split_table = build_split_table(tax)
    domain_names = sorted(tax["domains"])
    per_label_n = {label: 0 for label in LABELS}
    per_story_n = {}
    out = []
    for index, label in enumerate(labels):
        n = per_label_n[label]
        per_label_n[label] += 1
        domain = _cycle_pick(domain_names, seed, "dom:" + label, n)
        dom = tax["domains"][domain]
        stories = sorted(dom["scenarios"][label])
        m = per_story_n.get((label, domain), 0)
        per_story_n[(label, domain)] = m + 1
        sid = _cycle_pick(stories, seed, "story:%s:%s" % (label, domain), m)
        body = dom["scenarios"][label][sid]
        rng = random.Random("%s:%d" % (seed, index))

        axes = {}
        for axis, values in tax["axes"].items():
            weights = (tax.get("axis_weights") or {}).get(axis)
            axes[axis] = _weighted_choice(rng, {v: weights.get(v, 1) for v in values}) \
                if weights else rng.choice(values)

        if label == "fraud":
            typical = set(dom["typical_tactics"])
            tactic_weights = {t: (3 if t in typical else 1) for t in tax["tactics"]}
            k = _weighted_choice(rng, {kk: w for kk, w in TACTIC_COUNT_WEIGHTS})
            tactics = sorted(_weighted_sample_without_replacement(rng, tactic_weights, k))
            targets = sorted(body["target_data"])
            text = body["text"]
        else:
            tactics, targets, text = [], ["none"], body["text"]

        behavior = _weighted_choice(rng, tax["victim_behavior_weights"][label])
        lo_w, hi_w = tax["length_bands"][axes["length_band"]]["words"]
        target_words = int(round(lo_w + (hi_w - lo_w) * rng.uniform(0.4, 0.85)))
        first_speaker = "callee" if rng.random() < 0.75 else "caller"
        allow_disclaimer = bool(label == "legit_hard" and rng.random() < tax.get("disclaimer_rate", 0.15))
        record_seed = (int(seed) * 100003 + index) % (2 ** 31 - 1)

        rng2 = random.Random("%s:%d:p6" % (seed, index))      # separate stream: older fields stay unchanged
        entities = _sample_entities(tax, dom, rng, axes["caller_gender"])
        slang_markers = _sample_slang(tax, rng2, axes["formality"])
        plot_device = None
        if label == "fraud":
            plot_device = _weighted_choice(rng2, {k: v.get("weight", 1) for k, v in tax["plot_devices"].items()})
        opening = {"speaker": first_speaker, "text": _sample_opening(rng2, first_speaker, axes["formality"], entities)}

        scenario = {
            "id": "vsh-s%s-%06d" % (seed, index),
            "index": index,
            "label": label,
            "domain": domain,
            "scenario_id": sid,
            "scenario_text": text,
            "tactics": tactics,
            "target_data": targets,
            "victim_behavior": behavior,
            "split": split_table[(label, domain, sid)],
            "cell": cell_key(label, domain, sid, tactics, targets),
            "record_seed": record_seed,
            "target_words": target_words,
            "allow_disclaimer": allow_disclaimer,
            "first_speaker": first_speaker,
            "entities": entities,
            "slang_markers": slang_markers,
            "plot_device": plot_device,
            "opening": opening,
        }
        scenario.update(axes)
        if label == "fraud":
            scenario["fraud_type"] = domain
        out.append(scenario)
    return out
