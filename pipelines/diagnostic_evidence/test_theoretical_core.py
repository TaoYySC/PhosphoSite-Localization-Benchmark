#!/usr/bin/env python3
"""Scientific unit tests for Stage 3 theoretical features."""
from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

_CODE = Path(__file__).resolve()
while _CODE != _CODE.parent and not ((_CODE / "src" / "phosloc").is_dir() and (_CODE / "adapters").is_dir()):
    _CODE = _CODE.parent
if str(_CODE / "src") not in sys.path:
    sys.path.insert(0, str(_CODE / "src"))
if str(_CODE) not in sys.path:
    sys.path.insert(0, str(_CODE))

import numpy as np
import phosloc.theoretical_core as core  # noqa: E402
from pyteomics import mass  # noqa: E402


class TheoreticalCoreTest(unittest.TestCase):
    def peptide(self, sequence="ASTK", sites=(2, 3), count=1, charge=2, mode="HCD", other=()):
        return core.TheoreticalPeptide(sequence, sites, count, charge, mode, other)

    def test_a_adjacent_candidates(self):
        peptide = self.peptide()
        isomers = core.enumerate_isomers(peptide)
        self.assertEqual(isomers, [(2,), (3,)])
        summary, ions = core.compare_isomers(peptide, "i1", isomers[0], "i2", isomers[1])
        self.assertEqual(summary["discriminating_cleavage_count"], 1)
        self.assertEqual({row["cleavage_position"] for row in ions}, {2})
        self.assertEqual({row["ion_series"] for row in ions}, {"b", "y"})
        a = {(
            row["positional_isomer_id"], row["ion_series"], row["fragment_charge"]
        ): row for row in ions}
        self.assertAlmostEqual(
            a[("i1", "b", 1)]["theoretical_mz"] - a[("i2", "b", 1)]["theoretical_mz"],
            core.PHOSPHO_MASS, places=6,
        )

    def test_b_distant_candidates(self):
        peptide = self.peptide("ASAAATK", (2, 6))
        summary, ions = core.compare_isomers(peptide, "a", (2,), "b", (6,))
        self.assertEqual(summary["discriminating_cleavage_count"], 4)
        self.assertEqual({row["cleavage_position"] for row in ions}, {2, 3, 4, 5})

    def test_c_multiple_phosphates(self):
        peptide = self.peptide("ASTSYK", (2, 3, 4, 5), count=2, charge=3)
        isomers = core.enumerate_isomers(peptide)
        self.assertEqual(len(isomers), 6)
        fragments = core.fragment_ions(peptide, (2, 4))
        self.assertTrue(all(0 <= row["phosphorylation_count_in_fragment"] <= 2 for row in fragments))
        summary, _ = core.compare_isomers(peptide, "a", (2, 4), "b", (3, 5))
        self.assertGreater(summary["discriminating_cleavage_count"], 0)

    def test_d_no_positional_ambiguity(self):
        peptide = self.peptide("ASK", (2,))
        self.assertEqual(core.enumerate_isomers(peptide), [(2,)])
        aggregate = core.aggregate_pairwise([])
        self.assertTrue(np.isnan(aggregate["theoretical_sdi_opportunity"]))
        self.assertTrue(np.isnan(aggregate["min_pairwise_discriminating_ions"]))

    def test_e_hcd_and_etd_against_pyteomics(self):
        for mode, series_to_type in [("HCD", {"b": "b", "y": "y"}), ("ETD", {"c": "c", "z": "z-dot"})]:
            peptide = self.peptide(mode=mode)
            for ion in core.fragment_ions(peptide, (2,)):
                cleavage = ion["cleavage_position"]
                fragment = peptide.sequence[:cleavage] if ion["ion_series"] in {"b", "c"} else peptide.sequence[cleavage:]
                expected = mass.fast_mass(fragment, ion_type=series_to_type[ion["ion_series"]], charge=ion["fragment_charge"])
                if 2 <= cleavage and ion["ion_series"] in {"b", "c"} or 2 > cleavage and ion["ion_series"] in {"y", "z"}:
                    expected += core.PHOSPHO_MASS / ion["fragment_charge"]
                self.assertAlmostEqual(ion["theoretical_mz"], expected, places=8)

    def test_f_one_based_indexing(self):
        peptide = self.peptide("STK", (1, 2))
        first = core.fragment_ions(peptide, (1,))
        b1 = next(row for row in first if row["ion_series"] == "b" and row["ion_number"] == 1 and row["fragment_charge"] == 1)
        self.assertEqual(b1["phosphorylation_count_in_fragment"], 1)

    def test_g_other_modification_retained(self):
        base = self.peptide("AMSTK", (3, 4))
        oxidized = self.peptide("AMSTK", (3, 4), other=((2, core.OXIDATION_MASS, "Oxidation"),))
        plain = core.fragment_ions(base, (3,))
        ox = core.fragment_ions(oxidized, (3,))
        plain_b2 = next(x for x in plain if x["ion_series"] == "b" and x["ion_number"] == 2 and x["fragment_charge"] == 1)
        ox_b2 = next(x for x in ox if x["ion_series"] == "b" and x["ion_number"] == 2 and x["fragment_charge"] == 1)
        self.assertAlmostEqual(ox_b2["theoretical_mz"] - plain_b2["theoretical_mz"], core.OXIDATION_MASS, places=8)
        parsed = core.parse_mass_delta_sequence("AM[15.99491461957]S[79.966331]TK", "AMSTK", 1)
        self.assertEqual(parsed, oxidized.other_modifications)

    def test_h_symmetry_and_aggregation(self):
        peptide = self.peptide("ASAAATK", (2, 6))
        ab, _ = core.compare_isomers(peptide, "a", (2,), "b", (6,))
        ba, _ = core.compare_isomers(peptide, "b", (6,), "a", (2,))
        for field in ["discriminating_cleavage_count", "discriminating_ion_count", "distinct_discriminating_mz_count"]:
            self.assertEqual(ab[field], ba[field])
        aggregate = core.aggregate_pairwise([ab, ba])
        self.assertEqual(aggregate["min_pairwise_discriminating_cleavages"], ab["discriminating_cleavage_count"])
        self.assertEqual(aggregate["mean_pairwise_discriminating_cleavages"], ab["discriminating_cleavage_count"])

    def test_i_truth_independence(self):
        peptide = self.peptide()
        key = core.peptide_key(peptide)
        truth_a, truth_b = (2,), (3,)
        self.assertNotEqual(truth_a, truth_b)
        self.assertEqual(key, core.peptide_key(copy.deepcopy(peptide)))
        self.assertNotIn("truth", core.TheoreticalPeptide.__dataclass_fields__)

    def test_j_repeated_configuration_consistency(self):
        peptide = self.peptide("ASAAATK", (2, 6), charge=3)
        a = core.aggregate_pairwise([core.compare_isomers(peptide, "a", (2,), "b", (6,))[0]])
        b = core.aggregate_pairwise([core.compare_isomers(peptide, "a", (2,), "b", (6,))[0]])
        self.assertEqual(core.peptide_key(peptide), core.peptide_key(peptide))
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main(verbosity=2)
