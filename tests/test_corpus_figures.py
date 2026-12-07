"""Tests for tools/make_corpus_figures.py: Spanish labels, colour-blind-safe palette, data preparation and
(when matplotlib is installed) the rendered PNG/SVG files. No network."""
import json
import os
import struct
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "tests"), os.path.join(ROOT, "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import make_corpus_figures as mf  # noqa: E402
import stats  # noqa: E402
from fixtures import make_record  # noqa: E402

try:
    import matplotlib  # noqa: F401
    HAVE_MPL = True
except ImportError:  # pragma: no cover
    HAVE_MPL = False


def _stats_small():
    recs = []
    for i in range(12):
        label = ("fraud", "legit", "legit_hard")[i % 3]
        r = make_record(label, i)
        r["domain"] = ("bank_impersonation", "tech_support")[i % 2]
        r["generator"]["timestamp"] = "2026-11-26T10:%02d:00Z" % i
        recs.append(r)
    return stats.build_descriptive(recs, target_hours=1.0, generated_at="2026-11-27T10:00:00Z")


class LabelTests(unittest.TestCase):
    def test_every_class_and_family_has_a_spanish_label(self):
        with open(os.path.join(ROOT, "schema", "dialogue.schema.json"), encoding="utf-8") as fh:
            schema = json.load(fh)
        for dom in schema["properties"]["domain"]["enum"]:
            self.assertIn(dom, mf.FAMILY_ES, dom)
            self.assertNotEqual(mf.FAMILY_ES[dom], dom)
        for lab in schema["properties"]["label"]["enum"]:
            self.assertIn(lab, mf.CLASS_ES)
        self.assertEqual(mf.CLASS_ES["legit_hard"], "Legítimo difícil")

    def test_palette_is_distinct_and_hex(self):
        cols = [mf.CLASS_COLOUR[k] for k in ("fraud", "legit", "legit_hard")]
        self.assertEqual(len(set(cols)), 3)
        for c in cols:
            self.assertRegex(c, r"^#[0-9A-Fa-f]{6}$")
        hatches = [mf.CLASS_HATCH[k] for k in ("fraud", "legit", "legit_hard")]
        self.assertEqual(len(set(hatches)), 3, "classes must not rely on colour alone")


class NumberFormatTests(unittest.TestCase):
    def test_spanish_decimal_comma_and_group_space(self):
        self.assertEqual(mf.es_number(1234.5, 1), "1 234,5")
        self.assertEqual(mf.es_number(65.07, 1), "65,1")
        self.assertEqual(mf.es_number(3900, 0), "3 900")
        self.assertEqual(mf.es_number(12, 0), "12")

    def test_percent(self):
        self.assertEqual(mf.es_percent(62.04, 1), "62,0 %")


class DataPrepTests(unittest.TestCase):
    def setUp(self):
        self.s = _stats_small()

    def test_class_series_follows_fixed_class_order(self):
        rows = mf.class_series(self.s)
        self.assertEqual([r["label"] for r in rows], ["fraud", "legit", "legit_hard"])
        self.assertEqual(sum(r["dialogues"] for r in rows), 12)

    def test_family_series_sorted_by_fraud_then_name(self):
        rows = mf.family_series(self.s)
        self.assertEqual({r["family"] for r in rows}, {"bank_impersonation", "tech_support"})
        fr = [r["fraud"] for r in rows]
        self.assertEqual(fr, sorted(fr, reverse=True))
        self.assertEqual(sum(r["fraud"] + r["legit"] + r["legit_hard"] for r in rows), 12)

    def test_bxp_stats_from_summary(self):
        b = mf.bxp_stats({"min": 1, "p10": 2, "p25": 3, "median": 4, "mean": 4.5, "p75": 6, "p90": 8, "max": 10}, "x")
        self.assertEqual((b["whislo"], b["q1"], b["med"], b["q3"], b["whishi"]), (2, 3, 4, 6, 8))
        self.assertEqual(b["fliers"], [])
        self.assertEqual(b["label"], "x")

    def test_thin_series_keeps_ends_and_limit(self):
        xs = list(range(1, 2001))
        ys = [x * 0.5 for x in xs]
        tx, ty = mf.thin_series(xs, ys, 100)
        self.assertLessEqual(len(tx), 100)
        self.assertEqual((tx[0], tx[-1]), (1, 2000))
        self.assertEqual(len(tx), len(ty))
        self.assertEqual(mf.thin_series([1, 2], [3, 4], 100), ([1, 2], [3, 4]))

    def test_projection_point_uses_progress(self):
        p = mf.projection(self.s)
        self.assertEqual(p["target_hours"], 1.0)
        self.assertEqual(p["x_end"], self.s["progress"]["projected_total_dialogues"])


@unittest.skipUnless(HAVE_MPL, "matplotlib not available")
class RenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.s = _stats_small()
        cls.files = mf.render_all(cls.s, cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_four_figures_in_png_and_svg(self):
        names = sorted(os.path.basename(f) for f in self.files)
        for stem in ("fig_clases", "fig_familias", "fig_longitud", "fig_horas_acumuladas"):
            self.assertIn(stem + ".png", names)
            self.assertIn(stem + ".svg", names)
        for f in self.files:
            self.assertGreater(os.path.getsize(f), 1000)

    def test_png_is_300_dpi(self):
        path = os.path.join(self.tmp.name, "fig_clases.png")
        with open(path, "rb") as fh:
            data = fh.read()
        self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n")
        pos, ppm = 8, None
        while pos < len(data):
            length, kind = struct.unpack(">I4s", data[pos:pos + 8])
            if kind == b"pHYs":
                ppm = struct.unpack(">I", data[pos + 8:pos + 12])[0]
                break
            pos += 12 + length
        self.assertIsNotNone(ppm)
        self.assertAlmostEqual(ppm / 39.3701, 300, delta=1)

    def test_svg_labels_are_spanish_text(self):
        with open(os.path.join(self.tmp.name, "fig_clases.svg"), encoding="utf-8") as fh:
            svg = fh.read()
        self.assertIn("Fraude", svg)
        self.assertIn("Legítimo difícil", svg)
        self.assertNotIn("legit_hard", svg)
        with open(os.path.join(self.tmp.name, "fig_horas_acumuladas.svg"), encoding="utf-8") as fh:
            svg = fh.read()
        self.assertIn("Objetivo", svg)

    def test_rendering_is_deterministic(self):
        with tempfile.TemporaryDirectory() as d2:
            mf.render_all(self.s, d2)
            for stem in ("fig_clases.svg", "fig_familias.svg"):
                with open(os.path.join(self.tmp.name, stem), "rb") as a, open(os.path.join(d2, stem), "rb") as b:
                    self.assertEqual(a.read(), b.read(), stem)


if __name__ == "__main__":
    unittest.main()
