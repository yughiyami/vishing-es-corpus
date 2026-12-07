import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from corpus import miniyaml  # noqa: E402


class MiniYamlTests(unittest.TestCase):
    def test_scalars_and_nested_maps(self):
        doc = (
            "# comment\n"
            "version: \"1.0.0\"\n"
            "count: 3\n"
            "flag: true\n"
            "nothing: null\n"
            "outer:\n"
            "  inner:\n"
            "    key: plain text here   # trailing comment\n"
            "  other: 'it''s'\n"
        )
        data = miniyaml.loads(doc)
        self.assertEqual(data["version"], "1.0.0")
        self.assertEqual(data["count"], 3)
        self.assertIs(data["flag"], True)
        self.assertIsNone(data["nothing"])
        self.assertEqual(data["outer"]["inner"]["key"], "plain text here")
        self.assertEqual(data["outer"]["other"], "it's")

    def test_floats(self):
        data = miniyaml.loads("a: 0.15\nb: -2.5\nc: [0.5, 1]\nd: 1.2.3\n")
        self.assertEqual(data["a"], 0.15)
        self.assertEqual(data["b"], -2.5)
        self.assertEqual(data["c"], [0.5, 1])
        self.assertEqual(data["d"], "1.2.3")

    def test_flow_and_block_lists(self):
        doc = (
            "a: [x, y_z, \"q, r\"]\n"
            "b: []\n"
            "c:\n"
            "  - one\n"
            "  - 2\n"
            "  - \"three: 3\"\n"
        )
        data = miniyaml.loads(doc)
        self.assertEqual(data["a"], ["x", "y_z", "q, r"])
        self.assertEqual(data["b"], [])
        self.assertEqual(data["c"], ["one", 2, "three: 3"])

    def test_hash_inside_quotes_is_not_a_comment(self):
        data = miniyaml.loads('k: "a # b"\n')
        self.assertEqual(data["k"], "a # b")

    def test_unicode_and_escapes_in_double_quotes(self):
        data = miniyaml.loads('k: "Está \\"bien\\" señor"\n')
        self.assertEqual(data["k"], 'Está "bien" señor')

    def test_tabs_are_rejected(self):
        with self.assertRaises(miniyaml.YamlError):
            miniyaml.loads("a:\n\tb: 1\n")

    def test_bad_indentation_is_rejected(self):
        with self.assertRaises(miniyaml.YamlError):
            miniyaml.loads("a:\n    b: 1\n  c: 2\n")

    def test_empty_value_without_children_is_none(self):
        self.assertEqual(miniyaml.loads("a:\nb: 1\n"), {"a": None, "b": 1})


if __name__ == "__main__":
    unittest.main()
