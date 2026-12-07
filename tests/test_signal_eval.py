import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import signal_eval  # noqa: E402
from fixtures import make_record  # noqa: E402


def rec(label, rule_idx_text=None, model=3):
    r = make_record(label)
    r["first_fraud_signal_turn_model"] = model if label == "fraud" else None
    return r


class EvaluateRuleTests(unittest.TestCase):
    def test_counts_for_fraud_and_false_triggers_for_legit(self):
        fraud_hit = rec("fraud")                     # fixture turn 3 asks for the code: rule fires at 3, model says 3
        fraud_off = rec("fraud", model=5)            # rule fires at 3, model says 5 -> within one caller turn (diff 2)
        fraud_far = rec("fraud", model=1)            # diff 2 as well
        fraud_miss = rec("fraud")
        fraud_miss["turns"][3]["text"] = "Buenas tardes, ¿cómo le va?"
        fraud_miss["turns"][5]["text"] = "Muy amable, señora."
        legit = rec("legit")
        legit_bad = rec("legit_hard")
        legit_bad["turns"][3]["text"] = "Dígame el código que le llegó por mensaje."
        m = signal_eval.evaluate([fraud_hit, fraud_off, fraud_far, fraud_miss, legit, legit_bad])
        self.assertEqual(m["fraud"], 4)
        self.assertEqual(m["no_signal"], 1)
        self.assertEqual(m["exact"], 1)
        self.assertEqual(m["within_one_caller_turn"], 3)
        self.assertEqual(m["non_fraud"], 2)
        self.assertEqual(m["false_triggers"], 1)
        self.assertEqual(m["false_triggers_by_label"], {"legit": 0, "legit_hard": 1})
        self.assertAlmostEqual(m["no_signal_share"], 0.25)
        self.assertAlmostEqual(m["false_trigger_share"], 0.5)

    def test_custom_rule_function(self):
        m = signal_eval.evaluate([rec("fraud"), rec("legit")], rule=lambda turns: 1)
        self.assertEqual(m["exact"], 0)
        self.assertEqual(m["false_triggers"], 1)

    def test_empty_input(self):
        m = signal_eval.evaluate([])
        self.assertEqual((m["fraud"], m["non_fraud"], m["no_signal_share"]), (0, 0, 0.0))

    def test_misses_listing(self):
        miss = rec("fraud")
        miss["turns"][3]["text"] = "Buenas tardes, ¿cómo le va?"
        miss["turns"][5]["text"] = "Muy amable, señora."
        out = signal_eval.misses([miss, rec("fraud")])
        self.assertEqual([r["id"] for r in out], [miss["id"]])


if __name__ == "__main__":
    unittest.main()
