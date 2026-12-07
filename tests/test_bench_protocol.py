import csv
import hashlib
import json
import os
import random
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
sys.path.insert(0, os.path.join(ROOT, "tools"))

from baselines import protocol, report, recipes  # noqa: E402
from corpus import sampling  # noqa: E402
from fixtures import make_record  # noqa: E402

try:
    import sklearn  # noqa: F401
    import numpy  # noqa: F401
    HAVE_SK = True
except ImportError:                                           # pragma: no cover
    HAVE_SK = False

TAX = sampling.load_taxonomy(os.path.join(ROOT, "taxonomy.yaml"))
DOMAINS = ["bank_impersonation", "tech_support", "job_offer", "romance_scam", "prize_lottery"]
LABELS = ("fraud", "legit", "legit_hard")
FRAUD_W = ["codigo", "clave", "urgente", "transferir", "bloqueo", "tarjeta", "verificar", "deposito"]
LEGIT_W = ["visita", "pan", "queso", "cafe", "sabado", "tarde", "casa", "cita"]
HARD_W = ["recordatorio", "pago", "fecha", "cuota", "atraso", "banco", "oficina", "cita"]
FILLER = ["hola", "si", "bueno", "gracias", "entonces", "claro", "pues", "dime", "ahora", "luego", "senor", "aqui"]


def synth_records(seed=0, stories=8, per_story=2):
    rng = random.Random(seed)
    recs, idx = [], 0
    for d in DOMAINS:
        for lab in LABELS:
            pool = {"fraud": FRAUD_W, "legit": LEGIT_W, "legit_hard": HARD_W}[lab]
            for s in range(stories):
                sid = "%s_%s_%d" % (d[:4], lab, s)
                story_words = rng.sample(pool, 3)
                for k in range(per_story):
                    turns = []
                    for t in range(8):
                        sp = "callee" if t % 2 == 0 else "caller"
                        words = [rng.choice(FILLER) for _ in range(4)]
                        if sp == "caller":
                            words += [rng.choice(story_words), rng.choice(pool)]
                        rng.shuffle(words)
                        turns.append((sp, " ".join(words)))
                    rec = make_record(lab, idx, turns=turns, domain=d)
                    rec["scenario"] = dict(rec["scenario"], scenario_id=sid,
                                           cell="%s|%s|%s|v%d" % (lab, d, sid, k))
                    if lab == "fraud":
                        rec["fraud_type"] = d
                    recs.append(rec)
                    idx += 1
    return recs


def small_config(**over):
    base = dict(n_boot=20, wer_levels=(0.0, 0.2), fractions=(0.5, 1.0), n_unseen_families=1,
                recipes=("R0", "R1", "R2", "R3"), measure_wer_docs=5, shuffle_repeats=3)
    base.update(over)
    return protocol.make_config(**base)


class HelperTests(unittest.TestCase):
    def test_running_max(self):
        self.assertEqual(protocol.running_max([[1, 5], [3, 2], [2, 9]]), [[1, 5], [3, 5], [3, 9]])

    def test_first_alarm_fraction(self):
        fr = (0.5, 1.0)
        # dialogue 0 alarms at 0.5, dialogue 1 only at 1.0, dialogue 2 never
        cum_preds = [[1, 0, 0], [1, 1, 0]]
        self.assertEqual(protocol.first_alarm_fractions(cum_preds, fr), [0.5, 1.0, None])

    def test_summarise_first_alarm(self):
        s = protocol.summarise_first_alarm([0.5, 1.0, None, 0.5])
        self.assertEqual(s["n"], 4)
        self.assertAlmostEqual(s["never_share"], 0.25)
        self.assertEqual(s["median"], 0.5)
        self.assertEqual(protocol.summarise_first_alarm([None])["median"], None)

    def test_config_defaults_and_validation(self):
        cfg = protocol.make_config()
        self.assertGreaterEqual(cfg["n_boot"], 1000)
        self.assertEqual(cfg["wer_levels"], (0.0, 0.1, 0.2, 0.3, 0.4, 0.5))
        self.assertEqual(len(cfg["fractions"]), 10)
        self.assertEqual(cfg["fractions"][-1], 1.0)
        with self.assertRaises(ValueError):
            protocol.make_config(recipes=("R9",))


@unittest.skipUnless(HAVE_SK, "scikit-learn not installed")
class EndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.recs = synth_records()
        cls.results, cls.preds = protocol.run_all(cls.recs, TAX, small_config())

    def test_meta_and_splits(self):
        r = self.results
        self.assertEqual(r["meta"]["n_records"], len(self.recs))
        self.assertEqual(r["meta"]["seeds"]["split"], 13)
        self.assertEqual(r["meta"]["bootstrap"]["n_boot"], 20)
        self.assertTrue(r["leakage"]["controlled_group_overlap_is_zero"])
        self.assertEqual(sum(v["total"] for v in r["splits"]["counts"].values()), len(self.recs))
        self.assertEqual(len(r["splits"]["unseen_domains"]), 1)

    def test_main_table_has_every_recipe_and_metric_on_both_test_sets(self):
        for split in ("test", "test_unseen_family"):
            for rec in ("R0", "R1", "R2", "R3"):
                ci = self.results["main"][split][rec]["ci"]
                for k in ("precision", "recall", "f1", "macro_f1", "fpr_legit", "fpr_legit_hard", "auroc"):
                    self.assertIn(k, ci)
                    self.assertLessEqual(ci[k]["lo"], ci[k]["hi"])
        self.assertAlmostEqual(self.results["main"]["test"]["R0"]["ci"]["auroc"]["point"], 0.5)
        self.assertGreater(self.results["main"]["test"]["R2"]["ci"]["macro_f1"]["point"], 0.8)

    def test_mcnemar_between_adjacent_recipes(self):
        pairs = [(m["a"], m["b"]) for m in self.results["mcnemar"]["test"]]
        self.assertEqual(pairs, [("R0", "R1"), ("R1", "R2"), ("R2", "R3")])
        for m in self.results["mcnemar"]["test"]:
            self.assertTrue(0.0 <= m["p"] <= 1.0)

    def test_recipe_info_exposes_the_lexicon(self):
        info = self.results["recipes"]["R1"]
        self.assertTrue(info["lexicon"])
        self.assertTrue(set(info["lexicon"]) & set(FRAUD_W))

    def test_probes(self):
        p = self.results["probes"]
        for view in ("first_turn", "first_caller_turn", "callee_only", "caller_only", "masked"):
            for rec in ("R1", "R2", "R3"):
                self.assertIn("macro_f1", p["views"][view][rec]["ci"])
        self.assertIn("auroc", p["label_shuffle"]["R2"]["ci"])
        # a single shuffled model gives each label-correlated word a random (but consistent) weight, so one run can
        # land far from 0.5; the sanity claim is about the average over several shuffles
        rep = p["label_shuffle"]["R2"]["repeats"]
        self.assertEqual(rep["n"], 3)
        self.assertLessEqual(rep["auroc_min"], rep["auroc_mean"])
        self.assertLessEqual(rep["auroc_mean"], rep["auroc_max"])
        self.assertTrue(0.25 < rep["auroc_mean"] < 0.75, rep)

    def test_probe_views_hold_less_signal_than_the_full_dialogue(self):
        full = self.results["main"]["test"]["R2"]["ci"]["auroc"]["point"]
        first = self.results["probes"]["views"]["first_turn"]["R2"]["ci"]["auroc"]["point"]
        self.assertLess(first, full)

    def test_early_detection(self):
        e = self.results["early"]["R2"]
        self.assertEqual([x["fraction"] for x in e["fractions"]], [0.5, 1.0])
        last = e["fractions"][-1]
        self.assertIn("f1", last["snapshot"])
        self.assertIn("recall", last["cumulative"])
        full_main = self.results["main"]["test"]["R2"]["ci"]["f1"]["point"]
        self.assertAlmostEqual(last["snapshot"]["f1"]["point"], full_main)
        self.assertIn("median", e["first_alarm"])

    def test_cumulative_alarm_recall_is_monotone_in_the_fraction(self):
        rec = [x["cumulative"]["recall"]["point"] for x in self.results["early"]["R2"]["fractions"]]
        self.assertEqual(rec, sorted(rec))

    def test_noise_curve(self):
        n = self.results["noise"]
        self.assertEqual([lv["target_wer"] for lv in n["levels"]], [0.0, 0.2])
        lv0, lv2 = n["levels"]
        self.assertEqual(lv0["injected"]["injected_wer"], 0.0)
        self.assertAlmostEqual(lv2["injected"]["injected_wer"], 0.2, places=2)
        self.assertAlmostEqual(lv2["measured_wer_sample"], 0.2, delta=0.03)
        self.assertAlmostEqual(lv0["by_recipe"]["R2"]["f1"]["point"],
                               self.results["main"]["test"]["R2"]["ci"]["f1"]["point"])
        self.assertIn("fpr_legit_hard", lv2["by_recipe"]["R2"])

    def test_predictions_are_returned_for_the_test_sets(self):
        self.assertEqual(len(self.preds["test"]["ids"]), len(self.preds["test"]["labels"]))
        self.assertEqual(len(self.preds["test"]["R2"]["scores"]), len(self.preds["test"]["ids"]))

    def test_run_is_reproducible(self):
        again, _ = protocol.run_all(self.recs, TAX, small_config())
        self.assertEqual(json.dumps(again, sort_keys=True), json.dumps(self.results, sort_keys=True))

    def test_report_tables_and_csv(self):
        md = report.render_tables(self.results)
        for needle in ("## Main results", "McNemar", "## Shortcut and leakage probes", "## Early detection",
                       "## ASR-noise robustness", "R2", "label shuffle"):
            self.assertIn(needle, md)
        files = report.csv_files(self.results)
        for name in ("main_results.csv", "mcnemar.csv", "probes.csv", "early_detection.csv", "wer_curve.csv"):
            self.assertIn(name, files)
            self.assertGreater(len(files[name]), 1)
        header = files["wer_curve.csv"][0]
        for col in ("recipe", "target_wer", "f1", "f1_lo", "f1_hi", "fpr_legit", "fpr_legit_hard"):
            self.assertIn(col, header)


@unittest.skipUnless(HAVE_SK, "scikit-learn not installed")
class EmbeddingRecipeInPipelineTests(unittest.TestCase):
    def test_r4_runs_with_an_injected_embedder(self):
        vocab = {w: i for i, w in enumerate(FRAUD_W + LEGIT_W + HARD_W + FILLER + ["num", "nombre", "org"])}

        def embed(texts):
            out = []
            for t in texts:
                v = [0.0] * (len(vocab) + 1)
                for w in t.split():
                    v[vocab.get(w, len(vocab))] += 1.0
                n = sum(x * x for x in v) ** 0.5 or 1.0
                out.append([x / n for x in v])
            return out

        cfg = small_config(recipes=("R0", "R2", "R4"), wer_levels=(0.0, 0.3))
        res, _ = protocol.run_all(synth_records(), TAX, cfg, embedder=recipes.TurnEmbedder(embed))
        json.dumps(res)                 # float32 thresholds/scores from numpy must not leak into the results
        self.assertIn("R4", res["main"]["test"])
        self.assertIn("R4", res["early"])
        self.assertIn("R4", res["noise"]["levels"][1]["by_recipe"])
        self.assertEqual([(m["a"], m["b"]) for m in res["mcnemar"]["test"]], [("R0", "R2"), ("R2", "R4")])


@unittest.skipUnless(HAVE_SK, "scikit-learn not installed")
class CliTests(unittest.TestCase):
    def test_one_command_writes_everything_and_leaves_the_corpus_alone(self):
        import run_baselines
        with tempfile.TemporaryDirectory() as tmp:
            corpus = os.path.join(tmp, "corpus", "dialogues.jsonl")
            os.makedirs(os.path.dirname(corpus))
            with open(corpus, "w", encoding="utf-8", newline="\n") as fh:
                for r in synth_records():
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            def digest():
                with open(corpus, "rb") as fh:
                    return hashlib.sha256(fh.read()).hexdigest()

            before = digest()
            out = os.path.join(tmp, "results", "run")
            rc = run_baselines.main(["--corpus", corpus, "--out", out, "--n-boot", "20", "--embeddings", "off",
                                     "--wer-levels", "0,0.2", "--fractions", "0.5,1.0", "--unseen-families", "1",
                                     "--measure-wer-docs", "3"])
            self.assertEqual(rc, 0)
            self.assertEqual(before, digest())
            for rel in ("results.json", "tables.md", "leakage_report.json", "leakage_report.md", "environment.json",
                        "lexicon_R1.txt", "splits/train_ids.txt", "splits/dev_ids.txt", "splits/test_ids.txt",
                        "splits/test_unseen_family_ids.txt", "splits/manifest.json", "csv/main_results.csv",
                        "csv/wer_curve.csv", "csv/early_detection.csv", "csv/probes.csv", "csv/mcnemar.csv",
                        "predictions_test.csv"):
                self.assertTrue(os.path.exists(os.path.join(out, rel)), rel)
            with open(os.path.join(out, "results.json"), encoding="utf-8") as fh:
                res = json.load(fh)
            self.assertEqual(res["meta"]["corpus"]["sha256"], before)
            self.assertNotIn("R4", res["main"]["test"])
            self.assertIn("R4", res["meta"]["skipped"])
            with open(os.path.join(out, "csv", "main_results.csv"), encoding="utf-8", newline="") as fh:
                rows = list(csv.reader(fh))
            self.assertEqual(rows[0][0], "split")
            self.assertGreater(len(rows), 4)
            # the corpus directory received nothing new
            self.assertEqual(os.listdir(os.path.dirname(corpus)), ["dialogues.jsonl"])

    def test_refuses_to_write_inside_the_corpus_directory(self):
        import run_baselines
        with tempfile.TemporaryDirectory() as tmp:
            corpus = os.path.join(tmp, "corpus_v1", "dialogues.jsonl")
            os.makedirs(os.path.dirname(corpus))
            with open(corpus, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(synth_records()[0]) + "\n")
            with self.assertRaises(SystemExit):
                run_baselines.main(["--corpus", corpus, "--out", os.path.join(tmp, "corpus_v1", "res"),
                                    "--embeddings", "off"])


if __name__ == "__main__":
    unittest.main()
