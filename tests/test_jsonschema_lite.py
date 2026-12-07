import copy
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

from corpus import jsonschema_lite as jl  # noqa: E402
from fixtures import SCHEMA_PATH, make_record  # noqa: E402

with open(SCHEMA_PATH, encoding="utf-8") as fh:
    SCHEMA = json.load(fh)


def errors(rec):
    return jl.validate(rec, SCHEMA)


class PrimitiveTests(unittest.TestCase):
    def test_type_and_bool_is_not_integer(self):
        self.assertEqual(jl.validate(3, {"type": "integer"}), [])
        self.assertTrue(jl.validate(True, {"type": "integer"}))
        self.assertTrue(jl.validate(3.5, {"type": "integer"}))

    def test_nullable_type_list(self):
        s = {"type": ["integer", "null"], "minimum": 0}
        self.assertEqual(jl.validate(None, s), [])
        self.assertEqual(jl.validate(2, s), [])
        self.assertTrue(jl.validate(-1, s))
        self.assertTrue(jl.validate("a", s))

    def test_enum_const_pattern_length(self):
        self.assertTrue(jl.validate("x", {"enum": ["a", "b"]}))
        self.assertEqual(jl.validate(["none"], {"const": ["none"]}), [])
        self.assertTrue(jl.validate(["a"], {"const": ["none"]}))
        self.assertTrue(jl.validate("abc", {"type": "string", "pattern": "^x"}))
        self.assertTrue(jl.validate("", {"type": "string", "minLength": 1}))

    def test_array_keywords(self):
        s = {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 2, "uniqueItems": True}
        self.assertEqual(jl.validate(["a"], s), [])
        self.assertTrue(jl.validate([], s))
        self.assertTrue(jl.validate(["a", "b", "c"], s))
        self.assertTrue(jl.validate(["a", "a"], s))
        self.assertTrue(jl.validate([1], s))

    def test_object_keywords(self):
        s = {"type": "object", "required": ["a"], "additionalProperties": False,
             "properties": {"a": {"type": "string"}}}
        self.assertEqual(jl.validate({"a": "x"}, s), [])
        self.assertTrue(jl.validate({}, s))
        self.assertTrue(jl.validate({"a": "x", "b": 1}, s))

    def test_if_then_else_and_not(self):
        s = {"if": {"properties": {"k": {"const": 1}}, "required": ["k"]},
             "then": {"required": ["x"]}, "else": {"not": {"required": ["x"]}}}
        self.assertEqual(jl.validate({"k": 1, "x": 1}, s), [])
        self.assertTrue(jl.validate({"k": 1}, s))
        self.assertEqual(jl.validate({"k": 2}, s), [])
        self.assertTrue(jl.validate({"k": 2, "x": 1}, s))

    def test_error_messages_carry_path(self):
        msgs = jl.validate({"a": {"b": 1}}, {"properties": {"a": {"properties": {"b": {"type": "string"}}}}})
        self.assertIn("$.a.b", msgs[0])


class RecordSchemaTests(unittest.TestCase):
    def test_valid_records(self):
        self.assertEqual(errors(make_record("fraud")), [])
        self.assertEqual(errors(make_record("legit")), [])
        self.assertEqual(errors(make_record("legit_hard")), [])

    def test_fraud_requires_signal_turn_and_fraud_type(self):
        self.assertTrue(errors(make_record("fraud", first_fraud_signal_turn_model=None)))
        rec = make_record("fraud")
        del rec["fraud_type"]
        self.assertTrue(errors(rec))

    def test_legit_must_have_null_signal_turn_empty_tactics_none_target(self):
        self.assertTrue(errors(make_record("legit", first_fraud_signal_turn_model=2)))
        self.assertTrue(errors(make_record("legit", tactics=["urgency"])))
        self.assertTrue(errors(make_record("legit_hard", target_data=["otp_code"])))
        self.assertTrue(errors(make_record("legit", fraud_type="bank_impersonation")))

    def test_fraud_target_cannot_be_none(self):
        self.assertTrue(errors(make_record("fraud", target_data=["none"])))

    def test_bad_values(self):
        self.assertTrue(errors(make_record("fraud", id="abc")))
        self.assertTrue(errors(make_record("fraud", split="holdout")))
        self.assertTrue(errors(make_record("fraud", victim_behavior="angry")))
        rec = make_record("fraud")
        rec["scenario"]["region"] = "selva"
        self.assertTrue(errors(rec))
        rec = make_record("fraud")
        rec["turns"][0]["speaker"] = "bot"
        self.assertTrue(errors(rec))
        rec = make_record("fraud")
        rec["generator"]["timestamp"] = "yesterday"
        self.assertTrue(errors(rec))

    def test_too_few_turns(self):
        rec = make_record("fraud")
        rec["turns"] = rec["turns"][:2]
        self.assertTrue(errors(rec))

    def test_agrees_with_reference_jsonschema_when_available(self):
        try:
            import jsonschema
        except ImportError:
            self.skipTest("jsonschema not installed")
        mutations = [
            lambda r: r,
            lambda r: r.update(first_fraud_signal_turn_model=None),
            lambda r: r.update(label="legit"),
            lambda r: r.update(tactics=["x"]),
            lambda r: r.update(word_count=0),
            lambda r: r["turns"].pop(),
            lambda r: r.update(extra=1),
            lambda r: r["scenario"].pop("region"),
            lambda r: r.update(target_data=["none"]),
            lambda r: r.update(fraud_type="nope"),
        ]
        validator = jsonschema.Draft202012Validator(SCHEMA)
        for i, mut in enumerate(mutations):
            rec = make_record("fraud")
            mut(rec)
            ours = not errors(rec)
            theirs = validator.is_valid(copy.deepcopy(rec))
            self.assertEqual(ours, theirs, "mutation %d disagrees" % i)


if __name__ == "__main__":
    unittest.main()
