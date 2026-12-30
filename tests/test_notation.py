import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from phosloc.notation import notation, valid


class NotationTests(unittest.TestCase):
    def test_encoded_phosphoserine(self):
        seq, sites, other = notation("AAAsYAA", "encoded")
        self.assertEqual(seq, "AAASYAA")
        self.assertEqual(sites, [4])
        self.assertEqual(other, [])
        self.assertTrue(valid(seq, sites))

    def test_plain_modification(self):
        seq, sites, other = notation("AAAS[Phospho (STY)]AA", "plain")
        self.assertEqual(seq, "AAASAA")
        self.assertEqual(sites, [4])
        self.assertEqual(other, [])
        self.assertTrue(valid(seq, sites))

    def test_hash_site(self):
        seq, sites, other = notation("AAAS#AA", "hash")
        self.assertEqual(seq, "AAASAA")
        self.assertEqual(sites, [4])
        self.assertEqual(other, [])
        self.assertTrue(valid(seq, sites))

    def test_rejects_non_sty_site(self):
        self.assertFalse(valid("AAAAAAA", [4]))


if __name__ == "__main__":
    unittest.main()
