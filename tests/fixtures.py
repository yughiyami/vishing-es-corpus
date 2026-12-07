"""Shared test fixtures (no network, no files outside the repo)."""
import copy
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCHEMA_PATH = os.path.join(ROOT, "schema", "dialogue.schema.json")

_TURNS_FRAUD = [
    ("callee", "¿Aló?"),
    ("caller", "Buenas tardes, le habla Carlos del área de seguridad del Banco Mirador del Sur."),
    ("callee", "Ah, buenas tardes. ¿Qué pasó?"),
    ("caller", "Detectamos un consumo raro en su tarjeta. Necesito que me lea el código que le llegó por mensaje."),
    ("callee", "No sé, déjeme ver... ¿es seguro?"),
    ("caller", "Es urgente, señora, tiene cinco minutos o se pierde el dinero."),
]
_TURNS_LEGIT = [
    ("callee", "¿Aló?"),
    ("caller", "Hola tía, soy Lucía. Te llamo para avisarte que el sábado paso a visitarte."),
    ("callee", "Qué bueno, hijita. ¿A qué hora vienes?"),
    ("caller", "A las cuatro de la tarde, llevo pan y queso del mercado."),
    ("callee", "Perfecto, yo preparo el café."),
    ("caller", "Listo tía, un beso, nos vemos el sábado."),
]


def make_record(label="fraud", idx=0, split="train", turns=None, **over):
    base_turns = turns or (_TURNS_FRAUD if label == "fraud" else _TURNS_LEGIT)
    turn_objs = [{"speaker": s, "text": t} for s, t in base_turns]
    words = sum(len(t["text"].split()) for t in turn_objs)
    rec = {
        "id": "vsh-s1-%06d" % idx,
        "split": split,
        "label": label,
        "domain": "bank_impersonation",
        "tactics": ["authority", "urgency"] if label == "fraud" else [],
        "target_data": ["otp_code"] if label == "fraud" else ["none"],
        "victim_behavior": "hesitant",
        "scenario": {
            "scenario_id": "card_block_otp",
            "cell": "x",
            "caller_gender": "male",
            "victim_age_band": "50-64",
            "region": "lima",
            "formality": "formal",
            "length_band": "short",
        },
        "turns": turn_objs,
        "first_fraud_signal_turn_model": 3 if label == "fraud" else None,
        "first_fraud_signal_turn_rule": 3 if label == "fraud" else None,
        "word_count": words,
        "taxonomy_version": "1.0.0",
        "generator": {
            "model": "gemini-3.5-flash-lite",
            "prompt_version": "p1",
            "seed": 123,
            "run_seed": 1,
            "thinking_level": "minimal",
            "timestamp": "2026-11-26T10:00:00Z",
        },
    }
    if label == "fraud":
        rec["fraud_type"] = "bank_impersonation"
    rec = copy.deepcopy(rec)
    rec.update(over)
    return rec
