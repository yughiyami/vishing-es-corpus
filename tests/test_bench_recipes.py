import os
import random
import shutil
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from baselines import recipes  # noqa: E402

try:
    import sklearn  # noqa: F401
    import numpy  # noqa: F401
    HAVE_SK = True
except ImportError:                                           # pragma: no cover
    HAVE_SK = False

FRAUD_W = ["codigo", "clave", "urgente", "transferir", "bloqueo", "cuenta", "tarjeta", "verificar"]
LEGIT_W = ["mama", "visita", "pan", "queso", "cafe", "sabado", "tarde", "casa"]
FILLER = ["hola", "si", "bueno", "gracias", "entonces", "ya", "claro", "pues", "ok", "dime", "ahora", "luego"]


def toy_docs(n, seed, signal=3):
    """Separable toy corpus. Returns (docs, y) where a doc is [(speaker, tokens)] turns."""
    rng = random.Random(seed)
    docs, y = [], []
    for i in range(n):
        fraud = i % 2 == 0
        pool = FRAUD_W if fraud else LEGIT_W
        sig = [rng.choice(pool) for _ in range(signal)]
        filler = [rng.choice(FILLER) for _ in range(12)]
        words = sig + filler
        rng.shuffle(words)
        docs.append([("caller", words[:8]), ("callee", words[8:])])
        y.append(1 if fraud else 0)
    return docs, y


class LexiconTests(unittest.TestCase):
    def test_top_terms_are_fraud_indicative_and_respect_min_df(self):
        docs = [["codigo", "clave", "hola"], ["codigo", "urgente", "hola"], ["codigo", "clave", "si"],
                ["mama", "pan", "hola"], ["mama", "queso", "si"], ["pan", "visita", "hola"]]
        y = [1, 1, 1, 0, 0, 0]
        terms = recipes.top_log_odds_terms(docs, y, k=3, min_df=2)
        names = [t for t, _lo in terms]
        self.assertEqual(names[0], "codigo")
        self.assertIn("clave", names)
        self.assertNotIn("urgente", names)            # df = 1 < min_df
        self.assertNotIn("mama", names)               # indicative of the other class
        self.assertTrue(all(lo > 0 for _t, lo in terms))
        self.assertEqual(terms, sorted(terms, key=lambda x: (-x[1], x[0])))

    def test_counts_documents_not_tokens(self):
        docs = [["codigo"] * 50, ["hola"], ["hola"], ["hola"]]
        y = [1, 0, 0, 0]
        self.assertEqual(recipes.top_log_odds_terms(docs, y, k=5, min_df=2), [])      # df(codigo)=1

    def test_no_positive_class(self):
        self.assertEqual(recipes.top_log_odds_terms([["a"], ["b"]], [0, 0], k=3, min_df=1), [])


class SelectBestTests(unittest.TestCase):
    def cand(self, order, f1, au):
        return {"order": order, "dev_f1": f1, "dev_auroc": au}

    def test_prefers_higher_f1_then_auroc_then_earlier_grid_position(self):
        a, b, c = self.cand(0, 0.9, 0.95), self.cand(1, 0.95, 0.90), self.cand(2, 0.95, 0.90)
        self.assertEqual(recipes.select_best([a, b, c])["order"], 1)
        d = self.cand(3, 0.95, 0.99)
        self.assertEqual(recipes.select_best([a, b, c, d])["order"], 3)

    def test_none_auroc_is_worst(self):
        self.assertEqual(recipes.select_best([self.cand(0, 1.0, None), self.cand(1, 1.0, 0.5)])["order"], 1)


class MajorityTests(unittest.TestCase):
    def test_predicts_train_majority_and_scores_are_constant(self):
        docs, y = toy_docs(20, 1)
        y_major = [0] * 14 + [1] * 6
        fr = recipes.fit_recipe("R0", docs, y_major, docs, y_major)
        self.assertEqual(set(fr.predict(docs)), {0})
        self.assertEqual(len(set(fr.score(docs))), 1)
        fr2 = recipes.fit_recipe("R0", docs, [1] * 14 + [0] * 6, docs, y_major)
        self.assertEqual(set(fr2.predict(docs)), {1})

    def test_tie_goes_to_not_fraud(self):
        docs, y = toy_docs(10, 1)
        self.assertEqual(set(recipes.fit_recipe("R0", docs, y, docs, y).predict(docs)), {0})


class KeywordRecipeTests(unittest.TestCase):
    def test_lexicon_is_learned_from_train_only_and_threshold_from_dev(self):
        tr, ytr = toy_docs(60, 1)
        dv, ydv = toy_docs(30, 2)
        fr = recipes.fit_recipe("R1", tr, ytr, dv, ydv, seed=1)
        lex = fr.info["lexicon"]
        self.assertTrue(set(lex) & set(FRAUD_W))
        self.assertFalse(set(lex) & set(LEGIT_W))
        te, yte = toy_docs(30, 3)
        pred = fr.predict(te)
        acc = sum(int(p == t) for p, t in zip(pred, yte)) / float(len(yte))
        self.assertGreater(acc, 0.95)
        self.assertIn(fr.info["k"], recipes.R1_GRID_K)
        self.assertGreaterEqual(fr.info["dev_f1"], 0.95)

    def test_score_counts_distinct_lexicon_terms(self):
        rule = recipes.KeywordRule(["codigo", "clave"])
        self.assertEqual(rule.score([("caller", ["codigo", "codigo", "clave", "x"])]), 2.0)
        self.assertEqual(rule.score([]), 0.0)

    def test_unseen_test_words_cannot_enter_the_lexicon(self):
        tr, ytr = toy_docs(60, 1)
        dv, ydv = toy_docs(30, 2)
        fr = recipes.fit_recipe("R1", tr, ytr, dv, ydv, seed=1)
        self.assertNotIn("zzz_only_in_test", fr.info["lexicon"])


@unittest.skipUnless(HAVE_SK, "scikit-learn not installed")
class SklearnRecipeTests(unittest.TestCase):
    def setUp(self):
        self.tr, self.ytr = toy_docs(80, 1)
        self.dv, self.ydv = toy_docs(40, 2)
        self.te, self.yte = toy_docs(40, 3)

    def acc(self, fr):
        pred = fr.predict(self.te)
        return sum(int(p == t) for p, t in zip(pred, self.yte)) / float(len(self.yte))

    def test_r2_word_tfidf_logistic_regression(self):
        fr = recipes.fit_recipe("R2", self.tr, self.ytr, self.dv, self.ydv, seed=1)
        self.assertGreater(self.acc(fr), 0.95)
        self.assertEqual(len(fr.score(self.te)), len(self.te))
        self.assertIn(fr.info["C"], recipes.R2_GRID_C)
        self.assertEqual(fr.info["features"], "tfidf word 1-2gram")

    def test_r3_char_tfidf_linear_svm(self):
        fr = recipes.fit_recipe("R3", self.tr, self.ytr, self.dv, self.ydv, seed=1)
        self.assertGreater(self.acc(fr), 0.95)
        self.assertIn(fr.info["C"], recipes.R3_GRID_C)

    def test_deterministic(self):
        a = recipes.fit_recipe("R2", self.tr, self.ytr, self.dv, self.ydv, seed=1)
        b = recipes.fit_recipe("R2", self.tr, self.ytr, self.dv, self.ydv, seed=1)
        self.assertEqual(a.score(self.te), b.score(self.te))
        self.assertEqual(a.threshold, b.threshold)

    def test_label_shuffle_falls_to_chance(self):
        rng = random.Random(0)
        y_shuf = list(self.ytr)
        rng.shuffle(y_shuf)
        dv_shuf = list(self.ydv)
        rng.shuffle(dv_shuf)
        fr = recipes.fit_recipe("R2", self.tr, y_shuf, self.dv, dv_shuf, seed=1)
        self.assertLess(self.acc(fr), 0.85)

    def test_works_on_empty_documents(self):
        fr = recipes.fit_recipe("R2", self.tr, self.ytr, self.dv, self.ydv, seed=1)
        self.assertEqual(len(fr.score([[], [("caller", [])]])), 2)

    def test_unknown_recipe(self):
        with self.assertRaises(ValueError):
            recipes.fit_recipe("R9", self.tr, self.ytr, self.dv, self.ydv)


_VOCAB_INDEX = {w: i for i, w in enumerate(FRAUD_W + LEGIT_W + FILLER)}


def fake_embed(texts):
    """Deterministic bag-of-words embedding over the toy vocabulary (no model needed)."""
    out = []
    for t in texts:
        v = [0.0] * (len(_VOCAB_INDEX) + 1)
        for w in t.split():
            v[_VOCAB_INDEX.get(w, len(_VOCAB_INDEX))] += 1.0
        n = sum(x * x for x in v) ** 0.5 or 1.0
        out.append([x / n for x in v])
    return out


@unittest.skipUnless(HAVE_SK, "scikit-learn not installed")
class EmbeddingRecipeTests(unittest.TestCase):
    def test_r4_with_an_injected_embedder(self):
        tr, ytr = toy_docs(80, 1)
        dv, ydv = toy_docs(40, 2)
        te, yte = toy_docs(40, 3)
        emb = recipes.TurnEmbedder(fake_embed)
        fr = recipes.fit_recipe("R4", tr, ytr, dv, ydv, seed=1, embedder=emb)
        pred = fr.predict(te)
        acc = sum(int(p == t) for p, t in zip(pred, yte)) / float(len(yte))
        self.assertGreater(acc, 0.85)
        self.assertEqual(fr.info["features"], "frozen sentence embeddings (mean of turn vectors)")

    def test_numpy_float32_outputs_are_plain_python_floats(self):
        import json
        import numpy as np

        def embed32(texts):
            return np.asarray(fake_embed(texts), dtype="float32")

        tr, ytr = toy_docs(60, 1)
        dv, ydv = toy_docs(30, 2)
        fr = recipes.fit_recipe("R4", tr, ytr, dv, ydv, seed=1, embedder=recipes.TurnEmbedder(embed32))
        self.assertIs(type(fr.threshold), float)
        json.dumps({"thr": fr.threshold, "info": fr.info, "scores": fr.score(dv)})

    def test_turn_embedder_caches_texts(self):
        calls = []

        def counting(texts):
            calls.append(list(texts))
            return fake_embed(texts)

        emb = recipes.TurnEmbedder(counting)
        doc = [("caller", ["a", "b"]), ("callee", ["a", "b"]), ("caller", ["c"])]
        emb.matrix([doc, doc])
        self.assertEqual(sum(len(c) for c in calls), 2)             # "a b" and "c" once each
        emb.matrix([doc])
        self.assertEqual(sum(len(c) for c in calls), 2)

    def test_empty_doc_vector_is_zero(self):
        emb = recipes.TurnEmbedder(fake_embed)
        m = emb.matrix([[], [("caller", [])]])
        self.assertEqual(float(abs(m).sum()), 0.0)

    def test_r4_requires_an_embedder(self):
        tr, ytr = toy_docs(10, 1)
        with self.assertRaises(ValueError):
            recipes.fit_recipe("R4", tr, ytr, tr, ytr)


class LocalModelDiscoveryTests(unittest.TestCase):
    def test_finds_a_complete_snapshot_without_touching_the_network(self):
        tmp = tempfile.mkdtemp()
        try:
            snap = os.path.join(tmp, "hub", "models--sentence-transformers--paraphrase-multilingual-MiniLM-L12-v2",
                                "snapshots", "abc123")
            os.makedirs(snap)
            self.assertIsNone(recipes.find_local_snapshot(os.path.join(tmp, "hub"),
                                                          "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"))
            for name in ("config.json", "modules.json", "model.safetensors"):
                open(os.path.join(snap, name), "w").close()
            self.assertEqual(recipes.find_local_snapshot(os.path.join(tmp, "hub"),
                                                         "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"), snap)
            self.assertIsNone(recipes.find_local_snapshot(os.path.join(tmp, "hub"), "other/model"))
        finally:
            shutil.rmtree(tmp)


if __name__ == "__main__":
    unittest.main()
