import collections
import os
import random
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from baselines import noise  # noqa: E402

VOCAB = collections.Counter({"banco": 30, "cuenta": 20, "codigo": 15, "hola": 10, "casa": 5, "pan": 3, "sol": 2,
                             "luz": 2, "mesa": 1, "tren": 1})


def make_doc(n_words=400, turns=10):
    rng = random.Random(0)
    words = ["w%03d" % rng.randrange(1000) for _ in range(n_words)]
    per = n_words // turns
    return [("caller" if t % 2 else "callee", words[t * per:(t + 1) * per]) for t in range(turns)]


class LevenshteinTests(unittest.TestCase):
    def test_edit_distance_and_wer(self):
        self.assertEqual(noise.edit_distance("a b c".split(), "a b c".split()), 0)
        self.assertEqual(noise.edit_distance("a b c".split(), "a x c".split()), 1)
        self.assertEqual(noise.edit_distance("a b c".split(), "a c".split()), 1)
        self.assertEqual(noise.edit_distance("a c".split(), "a b c".split()), 1)
        self.assertEqual(noise.edit_distance([], "a b".split()), 2)
        self.assertAlmostEqual(noise.wer("a b c d".split(), "a x c".split()), 2 / 4.0)
        self.assertEqual(noise.wer([], []), 0.0)


class AllocationTests(unittest.TestCase):
    def test_counts_sum_to_target_and_respect_mix(self):
        for n, w in ((400, 0.1), (400, 0.5), (37, 0.3), (5, 0.4), (0, 0.3), (100, 0.0)):
            s, d, i = noise.allocate_errors(n, w, mix=(0.6, 0.25, 0.15))
            self.assertEqual(s + d + i, int(round(w * n)))
            self.assertGreaterEqual(min(s, d, i), 0)
            self.assertLessEqual(s + d, n)
        s, d, i = noise.allocate_errors(1000, 0.2, mix=(0.6, 0.25, 0.15))
        self.assertEqual((s, d, i), (120, 50, 30))

    def test_bad_mix_is_rejected(self):
        with self.assertRaises(ValueError):
            noise.allocate_errors(10, 0.1, mix=(0.5, 0.5, 0.5))


class SamplerTests(unittest.TestCase):
    def test_only_vocabulary_words_and_never_the_excluded_one(self):
        sampler = noise.VocabSampler(VOCAB)
        rng = random.Random(1)
        draws = [sampler.sample(rng, exclude="banco") for _ in range(500)]
        self.assertTrue(set(draws) <= set(VOCAB))
        self.assertNotIn("banco", draws)

    def test_frequency_weighted(self):
        sampler = noise.VocabSampler(VOCAB)
        rng = random.Random(2)
        draws = collections.Counter(sampler.sample(rng) for _ in range(4000))
        self.assertGreater(draws["banco"], draws["mesa"] * 5)

    def test_single_word_vocabulary_cannot_exclude(self):
        sampler = noise.VocabSampler({"solo": 1})
        self.assertEqual(sampler.sample(random.Random(0), exclude="solo"), "solo")

    def test_empty_vocabulary_is_rejected(self):
        with self.assertRaises(ValueError):
            noise.VocabSampler({})


class CorruptTests(unittest.TestCase):
    def setUp(self):
        self.sampler = noise.VocabSampler(VOCAB)
        self.doc = make_doc()

    def flat(self, doc):
        return [w for _s, toks in doc for w in toks]

    def test_zero_wer_is_identity(self):
        out, counts = noise.corrupt_doc(self.doc, 0.0, self.sampler, random.Random(1))
        self.assertEqual(out, self.doc)
        self.assertEqual((counts["S"], counts["D"], counts["I"]), (0, 0, 0))

    def test_structure_is_preserved(self):
        out, _ = noise.corrupt_doc(self.doc, 0.3, self.sampler, random.Random(1))
        self.assertEqual([s for s, _ in out], [s for s, _ in self.doc])
        self.assertEqual(len(out), len(self.doc))

    def test_length_arithmetic(self):
        out, c = noise.corrupt_doc(self.doc, 0.3, self.sampler, random.Random(1))
        self.assertEqual(len(self.flat(out)), c["N"] - c["D"] + c["I"])
        self.assertEqual(c["S"] + c["D"] + c["I"], int(round(0.3 * c["N"])))

    def test_measured_wer_matches_target(self):
        for target in (0.1, 0.2, 0.3, 0.4, 0.5):
            out, c = noise.corrupt_doc(self.doc, target, self.sampler, random.Random(7))
            measured = noise.wer(self.flat(self.doc), self.flat(out))
            # reference words are "wNNN" and all inserted/substituted words come from VOCAB, so alignments
            # cannot do better than the injected edits; it can only be equal
            self.assertAlmostEqual(measured, target, delta=0.01)
            self.assertLessEqual(measured, (c["S"] + c["D"] + c["I"]) / float(c["N"]) + 1e-9)

    def test_substitutions_come_from_vocabulary_and_differ_from_the_original(self):
        doc = [("caller", ["banco"] * 200), ("callee", ["cuenta"] * 200)]
        out, c = noise.corrupt_doc(doc, 0.4, self.sampler, random.Random(3), mix=(1.0, 0.0, 0.0))
        self.assertEqual((c["D"], c["I"]), (0, 0))
        changed = [(a, b) for a, b in zip(self.flat(doc), self.flat(out)) if a != b]
        self.assertEqual(len(changed), c["S"])
        self.assertTrue(all(b in VOCAB and a != b for a, b in changed))

    def test_deterministic_given_rng_seed(self):
        a, _ = noise.corrupt_doc(self.doc, 0.3, self.sampler, random.Random(5))
        b, _ = noise.corrupt_doc(self.doc, 0.3, self.sampler, random.Random(5))
        c, _ = noise.corrupt_doc(self.doc, 0.3, self.sampler, random.Random(6))
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_input_is_not_modified(self):
        snapshot = [(s, list(t)) for s, t in self.doc]
        noise.corrupt_doc(self.doc, 0.5, self.sampler, random.Random(1))
        self.assertEqual([(s, list(t)) for s, t in self.doc], snapshot)

    def test_empty_doc(self):
        out, c = noise.corrupt_doc([("caller", [])], 0.3, self.sampler, random.Random(1))
        self.assertEqual(out, [("caller", [])])
        self.assertEqual(c["N"], 0)


class CorruptCorpusTests(unittest.TestCase):
    def test_per_document_seeds_are_independent_of_other_documents(self):
        sampler = noise.VocabSampler(VOCAB)
        docs = [make_doc(60, 4), make_doc(80, 4), make_doc(100, 4)]
        full = noise.corrupt_docs(docs, 0.3, sampler, seed=9, keys=["a", "b", "c"])
        only_b = noise.corrupt_docs([docs[1]], 0.3, sampler, seed=9, keys=["b"])
        self.assertEqual(full[1][0], only_b[0][0])

    def test_levels_use_different_streams(self):
        sampler = noise.VocabSampler(VOCAB)
        docs = [make_doc(100, 4)]
        a = noise.corrupt_docs(docs, 0.2, sampler, seed=9, keys=["a"])[0][0]
        b = noise.corrupt_docs(docs, 0.3, sampler, seed=9, keys=["a"])[0][0]
        self.assertNotEqual(a, b)

    def test_summary_realised_wer(self):
        sampler = noise.VocabSampler(VOCAB)
        docs = [make_doc(100, 4) for _ in range(5)]
        res = noise.corrupt_docs(docs, 0.3, sampler, seed=1, keys=list("abcde"))
        summary = noise.summarise_counts([c for _d, c in res])
        self.assertEqual(summary["N"], 500)
        self.assertAlmostEqual(summary["injected_wer"], 0.3, places=6)


if __name__ == "__main__":
    unittest.main()
