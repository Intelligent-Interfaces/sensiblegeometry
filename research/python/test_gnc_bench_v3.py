"""
Unit tests for the rehabilitated GNC-Bench v3 synthetic evaluation protocol.

Covers:
  1. Disjoint train/val/test split seed mapping.
  2. Exact uniform timestamp spacing (diff(t) == dt).
  3. Frozen validation threshold fitting and application to untouched test data.
  4. Undefined classes returning None / defined=False (never fake 0.0 or 0.5).
  5. Output collision protection (historical v2 guard + overwrite refusal).
  6. Reproducible seeded dataset generation and model runs.
  7. Known-input ROC AUC, FAR, and TPR metric verification.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from research.python.dataset_loaders import SyntheticWindSequenceGenerator
from research.python.benchmark_suite import (
    HISTORICAL_V2_PATH,
    assert_disjoint_splits,
    compare_endpoint_provenance,
    compute_roc_curve,
    evaluate_frozen_thresholds,
    fit_validation_thresholds,
    generate_synthetic_dataset,
    parse_porcelain_lines,
    resolve_output_path,
    run_single_seed,
    split_seeds,
)


class TestGNCBenchV3Protocol(unittest.TestCase):
    def test_disjoint_splits(self):
        seeds = [42, 43, 44, 45]
        assert_disjoint_splits(seeds)
        all_split_seeds = [v for s in seeds for v in split_seeds(s).values()]
        self.assertEqual(len(all_split_seeds), len(set(all_split_seeds)))
        with self.assertRaises(ValueError):
            split_seeds(10000)

    def test_timestamp_spacing_matches_dt(self):
        gen = SyntheticWindSequenceGenerator(sample_rate=200.0, seed=7)
        seq = gen.generate_sequence(duration_sec=2.5)
        self.assertEqual(len(seq["time"]), 500)
        diffs = np.diff(seq["time"])
        self.assertTrue(np.allclose(diffs, 0.005, atol=1e-12))

    def test_frozen_threshold_application_on_known_inputs(self):
        # Validation class-2 errors: [10, 20, 30, 40, 50] -> 10th percentile (90% TPR) = 14.0
        val_errors = np.array([1.0, 2.0, 10.0, 20.0, 30.0, 40.0, 50.0])
        val_labels = np.array([1, 1, 2, 2, 2, 2, 2])
        frozen = fit_validation_thresholds(val_errors, val_labels, target_tprs=[90])
        self.assertAlmostEqual(frozen["tpr_90pct"], 14.0, places=6)

        # Untouched test errors: class 1 has [5.0, 15.0] (1/2 > 14.0 -> 50% FAR)
        # class 2 has [12.0, 25.0, 35.0, 45.0] (3/4 > 14.0 -> 75% TPR)
        test_errors = np.array([5.0, 15.0, 12.0, 25.0, 35.0, 45.0])
        test_labels = np.array([1, 1, 2, 2, 2, 2])
        res = evaluate_frozen_thresholds(test_errors, test_labels, frozen)
        self.assertAlmostEqual(res["tpr_90pct"]["threshold"], 14.0, places=6)
        self.assertAlmostEqual(res["tpr_90pct"]["test_far_pct"], 50.0, places=6)
        self.assertAlmostEqual(res["tpr_90pct"]["test_tpr_pct"], 75.0, places=6)

    def test_undefined_classes_return_none_not_zero(self):
        errors = np.array([0.1, 0.2, 0.3, 0.4])
        labels_no_class2 = np.array([0, 1, 1, 0])
        roc = compute_roc_curve(errors, labels_no_class2)
        self.assertFalse(roc["defined"])
        self.assertIsNone(roc["auc"])

        frozen = fit_validation_thresholds(errors, labels_no_class2, target_tprs=[90])
        self.assertIsNone(frozen["tpr_90pct"])
        ev = evaluate_frozen_thresholds(errors, labels_no_class2, frozen)
        self.assertIsNone(ev["tpr_90pct"]["test_far_pct"])
        self.assertIsNone(ev["tpr_90pct"]["test_tpr_pct"])

    def test_known_exact_roc_auc_including_ties(self):
        # Perfect separation: class 1 all < 1.0, class 2 all > 10.0 -> exact AUC == 1.0
        errors = np.array([0.1, 0.2, 0.3, 10.5, 11.0, 12.0])
        labels = np.array([1, 1, 1, 2, 2, 2])
        roc = compute_roc_curve(errors, labels)
        self.assertTrue(roc["defined"])
        self.assertAlmostEqual(roc["auc"], 1.0, places=12)

        # Partial overlap with tie: neg=[1, 2, 3], pos=[2, 4]
        # Pairs (pos > neg) + 0.5*(pos == neg): (2>1)+(2==2)*0.5 + (4>1)+(4>2)+(4>3) = 4.5 / 6 = 0.75
        errors_tie = np.array([1.0, 2.0, 3.0, 2.0, 4.0])
        labels_tie = np.array([1, 1, 1, 2, 2])
        roc_tie = compute_roc_curve(errors_tie, labels_tie)
        self.assertTrue(roc_tie["defined"])
        self.assertAlmostEqual(roc_tie["auc"], 0.75, places=12)

    def test_output_collision_protection(self):
        # Historical v2 directory and file must be rejected unconditionally
        with self.assertRaises(ValueError):
            resolve_output_path(HISTORICAL_V2_PATH.parent, overwrite=True)

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_a"
            out_file = resolve_output_path(run_dir, overwrite=False)
            run_dir.mkdir(parents=True, exist_ok=True)
            out_file.write_text("{}", encoding="utf-8")

            with self.assertRaises(FileExistsError):
                resolve_output_path(run_dir, overwrite=False)
            self.assertEqual(resolve_output_path(run_dir, overwrite=True), out_file)

    def test_porcelain_parsing_preserves_staged_and_unstaged_prefixes(self):
        raw = " M unstaged.py\nM  staged.py\nMM both.py\n?? untracked.md\n"
        parsed = parse_porcelain_lines(raw)
        self.assertEqual(parsed, [" M unstaged.py", "M  staged.py", "MM both.py", "?? untracked.md"])
        self.assertTrue(parsed[0].startswith(" M "))
        self.assertTrue(parsed[1].startswith("M  "))

    def test_endpoint_provenance_comparison(self):
        base = {
            "git": {"commit": "abc123", "working_tree_clean": True, "dirty_files": []},
            "script_sha256": "h1",
            "dataset_loader_sha256": "h2",
            "clifford_ltc_sha256": "h3",
        }
        self.assertTrue(compare_endpoint_provenance(base, dict(base)))

        dirty_post = {
            **base,
            "git": {"commit": "abc123", "working_tree_clean": False, "dirty_files": [" M foo.py"]},
        }
        self.assertFalse(compare_endpoint_provenance(base, dirty_post))

        no_git = {
            **base,
            "git": {"commit": "unknown", "working_tree_clean": None, "dirty_files": None},
        }
        self.assertIsNone(compare_endpoint_provenance(no_git, no_git))

    def test_reproducible_seeded_generation_and_short_run(self):
        _, mv1, tgt1 = generate_synthetic_dataset(seed=10042, duration_sec=0.5)
        _, mv2, tgt2 = generate_synthetic_dataset(seed=10042, duration_sec=0.5)
        self.assertTrue(np.array_equal(mv1, mv2))
        self.assertTrue(np.array_equal(tgt1, tgt2))

        r1 = run_single_seed(42, device=torch.device("cpu"), train_epochs=1, train_duration_sec=0.5, val_duration_sec=0.5, test_duration_sec=0.5)
        r2 = run_single_seed(42, device=torch.device("cpu"), train_epochs=1, train_duration_sec=0.5, val_duration_sec=0.5, test_duration_sec=0.5)
        for m in ["Zero", "PID", "MLP", "NeuralODE", "CliffordLTC"]:
            self.assertAlmostEqual(r1["models"][m]["test_mse"], r2["models"][m]["test_mse"], places=6)


if __name__ == "__main__":
    unittest.main()
