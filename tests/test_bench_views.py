import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

from baselines import views  # noqa: E402
from fixtures import make_record  # noqa: E402

TURNS = [("callee", "¿Aló?"),
         ("caller", "Buenas, le habla Carlos Quispe del Banco Mirador del Sur."),
         ("callee", "Sí, dígame, soy Rosa."),
         ("caller", "Necesito el código: cero cero dos nueve cuatro."),
         ("callee", "Ya, ochenta soles pues."),
         ("caller", "Gracias, señora Rosa.")]


def doc():
    return views.doc_from_record(make_record("fraud", 0, turns=TURNS))


class DocTests(unittest.TestCase):
    def test_doc_from_record_normalises_tokens_and_keeps_speakers(self):
        d = doc()
        self.assertEqual([s for s, _ in d], ["callee", "caller", "callee", "caller", "callee", "caller"])
        self.assertEqual(d[0][1], ["alo"])
        self.assertEqual(d[3][1][:3], ["necesito", "el", "codigo"])

    def test_doc_text_joins_turns(self):
        self.assertEqual(views.doc_text([("a", ["x", "y"]), ("b", []), ("a", ["z"])]), "x y z")


class ViewTests(unittest.TestCase):
    def test_full_is_identity(self):
        d = doc()
        self.assertEqual(views.apply_view(d, "full"), d)

    def test_first_turn_is_only_the_first_turn_whoever_speaks(self):
        v = views.apply_view(doc(), "first_turn")
        self.assertEqual(v, doc()[:1])
        self.assertEqual(v[0][0], "callee")

    def test_first_caller_turn(self):
        v = views.apply_view(doc(), "first_caller_turn")
        self.assertEqual(len(v), 1)
        self.assertEqual(v[0][0], "caller")
        self.assertIn("carlos", v[0][1])

    def test_speaker_filters(self):
        self.assertTrue(all(s == "callee" for s, _ in views.apply_view(doc(), "callee_only")))
        self.assertEqual(len(views.apply_view(doc(), "callee_only")), 3)
        self.assertEqual(len(views.apply_view(doc(), "caller_only")), 3)

    def test_no_caller_turn_gives_an_empty_doc(self):
        d = [("callee", ["alo"]), ("callee", ["si"])]
        self.assertEqual(views.apply_view(d, "first_caller_turn"), [])

    def test_unknown_view(self):
        with self.assertRaises(ValueError):
            views.apply_view(doc(), "bogus")

    def test_masked_requires_a_masker(self):
        with self.assertRaises(ValueError):
            views.apply_view(doc(), "masked")


class PrefixTests(unittest.TestCase):
    def test_fraction_of_turns_rounded_up_with_a_floor_of_one(self):
        d = doc()                                          # 6 turns
        self.assertEqual(len(views.prefix(d, 0.1)), 1)
        self.assertEqual(len(views.prefix(d, 0.5)), 3)
        self.assertEqual(len(views.prefix(d, 0.51)), 4)
        self.assertEqual(len(views.prefix(d, 1.0)), 6)

    def test_bad_fraction(self):
        with self.assertRaises(ValueError):
            views.prefix(doc(), 0.0)
        with self.assertRaises(ValueError):
            views.prefix(doc(), 1.5)


class MaskTests(unittest.TestCase):
    def setUp(self):
        self.masker = views.Masker(person_tokens=["Carlos", "Rosa", "Quispe"], phrases=["Banco Mirador del Sur"])

    def test_digits_and_number_words_become_one_placeholder(self):
        out = self.masker.mask_tokens("el codigo cero cero dos nueve cuatro y 12345 son".split())
        self.assertEqual(out, ["el", "codigo", "num", "y", "num", "son"])

    def test_amount_words_and_veinti_compounds(self):
        self.assertEqual(self.masker.mask_tokens("ochenta soles y veintitres dias".split()),
                         ["num", "soles", "y", "num", "dias"])

    def test_article_un_una_are_not_numbers(self):
        self.assertEqual(self.masker.mask_tokens("un banco y una casa".split()), ["un", "banco", "y", "una", "casa"])

    def test_person_tokens_and_org_phrases(self):
        toks = "le habla carlos quispe del banco mirador del sur senora rosa".split()
        self.assertEqual(self.masker.mask_tokens(toks),
                         ["le", "habla", "nombre", "nombre", "del", "org", "senora", "nombre"])

    def test_org_words_alone_are_kept(self):
        self.assertEqual(self.masker.mask_tokens("el banco cobra".split()), ["el", "banco", "cobra"])

    def test_masked_view_on_a_doc(self):
        v = views.apply_view(doc(), "masked", self.masker)
        flat = [w for _s, t in v for w in t]
        for forbidden in ("carlos", "rosa", "quispe", "cero", "ochenta", "mirador"):
            self.assertNotIn(forbidden, flat)
        self.assertIn("num", flat)
        self.assertEqual(len(v), 6)

    def test_masker_from_taxonomy(self):
        tax = {"fictional_entities": {"first_names_f": ["Rosa"], "first_names_m": ["Carlos"], "surnames": ["Ñahui"],
                                      "orgs": {"bank": ["Banco Mirador del Sur"], "remote_app": ["ConectaPC"]}}}
        m = views.Masker.from_taxonomy(tax)
        self.assertEqual(m.mask_tokens("rosa nahui usa conectapc".split()), ["nombre", "nombre", "usa", "org"])


if __name__ == "__main__":
    unittest.main()
