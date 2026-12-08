"""
Section 3 Gate Unit Tests for Observable-Sensor Event Benchmark
===============================================================
Verifies metric definitions on known scores, tie handling, absent classes,
split isolation, frozen validation thresholds, strict causality (no future
leakage), single-seed uncertainty handling, and historical artifact protection.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.python.clifford_ltc import PyTorchCliffordLiquidNetwork
from research.python.event_benchmark import (
    LABEL_NOMINAL,
    LABEL_SUSTAINED,
    LABEL_TRANSIENT,
    MLPForecaster,
    assert_disjoint_against_prior_runs,
    assert_disjoint_event_splits,
    build_split_sequences,
    calibrate_threshold,
    count_active_params_via_grad,
    derive_sequence_seed,
    evaluate_scores_against_labels,
    score_sequence_for_model,
    summarize_metric,
)


class TestEventBenchmarkGate(unittest.TestCase):
    def test_known_scores_and_detection_delay(self) -> None:
        seq_nom = {
            "dt": 0.1,
            "labels": np.array([LABEL_NOMINAL] * 5),
            "event_meta": {"seq_type": "nominal", "onset_idx": None, "end_idx": None},
        }
        seq_trn = {
            "dt": 0.1,
            "labels": np.array([LABEL_NOMINAL, LABEL_TRANSIENT, LABEL_TRANSIENT, LABEL_NOMINAL, LABEL_NOMINAL]),
            "event_meta": {"seq_type": "transient", "onset_idx": 1, "end_idx": 3},
        }
        seq_sus = {
            "dt": 0.1,
            "labels": np.array([LABEL_NOMINAL, LABEL_SUSTAINED, LABEL_SUSTAINED, LABEL_SUSTAINED, LABEL_NOMINAL]),
            "event_meta": {"seq_type": "sustained", "onset_idx": 1, "end_idx": 4},
        }
        scores = [
            np.array([0.1, 0.2, 0.1, 0.3, 0.2]),  # nominal: all < 0.5
            np.array([0.1, 0.6, 0.4, 0.1, 0.1]),  # transient: 1 of 2 >= 0.5
            np.array([0.1, 0.4, 0.8, 0.9, 0.1]),  # sustained: detected at onset+1 (0.1s), 2 of 3 >= 0.5
        ]
        res = evaluate_scores_against_labels(scores, [seq_nom, seq_trn, seq_sus], threshold=0.5)
        self.assertAlmostEqual(res["sustained_tpr"], 2.0 / 3.0, places=6)
        self.assertAlmostEqual(res["nominal_far"], 0.0, places=6)
        self.assertAlmostEqual(res["transient_far"], 0.5, places=6)
        self.assertAlmostEqual(res["auc_sustained_vs_nominal"], 1.0, places=6)
        self.assertAlmostEqual(res["missed_event_rate"], 0.0, places=6)
        self.assertAlmostEqual(res["median_detection_delay_sec"], 0.1, places=6)

    def test_ties_constant_score_yields_half_auc(self) -> None:
        seqs = build_split_sequences(42, n_train=2, n_val=3, n_test=3, duration_sec=1.0, dt=0.05)["test"]
        scores = [score_sequence_for_model("ConstantScore", None, s["obs"], dt=0.05) for s in seqs]
        res = evaluate_scores_against_labels(scores, seqs, threshold=0.0)
        self.assertAlmostEqual(res["auc_sustained_vs_nominal"], 0.5, places=6)
        self.assertAlmostEqual(res["auc_sustained_vs_transient"], 0.5, places=6)

    def test_absent_classes_return_none(self) -> None:
        nom_only = {
            "dt": 0.1,
            "labels": np.array([LABEL_NOMINAL] * 10),
            "event_meta": {"seq_type": "nominal", "onset_idx": None, "end_idx": None},
        }
        scores = [np.linspace(0.0, 1.0, 10)]
        self.assertIsNone(calibrate_threshold(scores[0], nom_only["labels"]))
        res = evaluate_scores_against_labels(scores, [nom_only], threshold=0.5)
        self.assertIsNone(res["sustained_tpr"])
        self.assertIsNone(res["transient_far"])
        self.assertIsNone(res["auc_sustained_vs_nominal"])
        self.assertIsNone(res["auc_sustained_vs_transient"])
        self.assertIsNone(res["missed_event_rate"])
        self.assertIsNone(res["median_detection_delay_sec"])

    def test_split_isolation_and_train_nominal_only(self) -> None:
        assert_disjoint_event_splits([42, 43, 44, 142, 7123], 9)
        splits_42 = build_split_sequences(42, n_train=4, n_val=6, n_test=6, duration_sec=2.0, dt=0.05)
        splits_142 = build_split_sequences(142, n_train=4, n_val=6, n_test=6, duration_sec=2.0, dt=0.05)
        all_42 = {s["seed"] for k in ("train", "val", "test") for s in splits_42[k]}
        all_142 = {s["seed"] for k in ("train", "val", "test") for s in splits_142[k]}
        self.assertTrue(all_42.isdisjoint(all_142))
        splits = splits_42
        train_seeds = {s["seed"] for s in splits["train"]}
        val_seeds = {s["seed"] for s in splits["val"]}
        test_seeds = {s["seed"] for s in splits["test"]}
        self.assertTrue(train_seeds.isdisjoint(val_seeds))
        self.assertTrue(train_seeds.isdisjoint(test_seeds))
        self.assertTrue(val_seeds.isdisjoint(test_seeds))
        for s in splits["train"]:
            self.assertEqual(s["event_meta"]["seq_type"], "nominal")
            self.assertTrue(np.all(s["labels"] == LABEL_NOMINAL))

    def test_strict_causality_no_future_leakage(self) -> None:
        rng = np.random.default_rng(7)
        obs = rng.normal(0.0, 1.0, size=(30, 3)).astype(np.float32)
        obs_future_perturbed = obs.copy()
        obs_future_perturbed[15:] += 50.0

        torch.manual_seed(0)
        mlp = MLPForecaster(hidden=8)
        torch.manual_seed(0)
        cltc = PyTorchCliffordLiquidNetwork(num_nodes=1, inputs_per_node=1)

        for name, model in [
            ("ConstantScore", None),
            ("TimeWindowControl", None),
            ("InputNormDetector", None),
            ("PersistenceForecaster", None),
            ("MLPForecaster", mlp),
            ("CliffordLTCForecaster", cltc),
        ]:
            s1 = score_sequence_for_model(name, model, obs, dt=0.02)
            s2 = score_sequence_for_model(name, model, obs_future_perturbed, dt=0.02)
            # Scores up to index 14 must be strictly identical despite huge perturbation at t >= 15
            np.testing.assert_allclose(s1[:15], s2[:15], atol=1e-7, rtol=0.0, err_msg=f"Future leakage in {name}")

    def test_frozen_validation_threshold_transfer(self) -> None:
        val_scores = np.array([0.1, 0.2, 0.6, 0.7, 0.8, 0.9, 1.0])
        val_labels = np.array([
            LABEL_NOMINAL, LABEL_NOMINAL,
            LABEL_SUSTAINED, LABEL_SUSTAINED, LABEL_SUSTAINED, LABEL_SUSTAINED, LABEL_SUSTAINED,
        ])
        frozen_thr = calibrate_threshold(val_scores, val_labels, target_tpr=0.80)
        self.assertIsNotNone(frozen_thr)
        self.assertAlmostEqual(frozen_thr, float(np.quantile([0.6, 0.7, 0.8, 0.9, 1.0], 0.20)), places=6)

        test_seq = {
            "dt": 0.1,
            "labels": np.array([LABEL_NOMINAL, LABEL_NOMINAL, LABEL_SUSTAINED, LABEL_SUSTAINED]),
            "event_meta": {"seq_type": "sustained", "onset_idx": 2, "end_idx": 4},
        }
        # Evaluate with frozen validation threshold; shifting test scores must not alter threshold
        res_low = evaluate_scores_against_labels([np.array([0.0, 0.0, 0.1, 0.1])], [test_seq], threshold=frozen_thr)
        res_high = evaluate_scores_against_labels([np.array([0.0, 0.0, 5.0, 5.0])], [test_seq], threshold=frozen_thr)
        self.assertAlmostEqual(res_low["threshold"], frozen_thr, places=6)
        self.assertAlmostEqual(res_high["threshold"], frozen_thr, places=6)
        self.assertAlmostEqual(res_low["sustained_tpr"], 0.0, places=6)
        self.assertAlmostEqual(res_high["sustained_tpr"], 1.0, places=6)

    def test_clifford_and_zero_mlp_active_param_count_via_grad(self) -> None:
        torch.manual_seed(0)
        cltc = PyTorchCliffordLiquidNetwork(num_nodes=1, inputs_per_node=1)
        active, registered = count_active_params_via_grad("CliffordLTCForecaster", cltc, dt=0.02)
        self.assertEqual(registered, 16)
        self.assertEqual(active, 11)

        zero_mlp = MLPForecaster(hidden=16)
        with torch.no_grad():
            for p in zero_mlp.parameters():
                p.zero_()
        mlp_active, mlp_reg = count_active_params_via_grad("MLPForecaster", zero_mlp, dt=0.02)
        self.assertEqual(mlp_reg, 115)
        self.assertEqual(mlp_active, 115)

    def test_burn_in_onset_delays_and_pre_onset_flag(self) -> None:
        # Sequence 0: event started during burn-in (true_onset=1, scored_onset=4); score already >= 0.5 at idx 3
        seq_burn_in = {
            "dt": 0.1,
            "labels": np.array([LABEL_NOMINAL, LABEL_SUSTAINED, LABEL_SUSTAINED, LABEL_SUSTAINED, LABEL_SUSTAINED, LABEL_SUSTAINED]),
            "event_meta": {
                "seq_type": "sustained",
                "eval_start_idx": 4,
                "true_onset_idx": 1,
                "scored_onset_idx": 4,
                "onset_idx": 4,
                "end_idx": 6,
            },
        }
        # Sequence 1: scored_onset=0 (no preceding score -> pre_onset_above_threshold must be None)
        seq_no_prev = {
            "dt": 0.1,
            "labels": np.array([LABEL_SUSTAINED, LABEL_SUSTAINED, LABEL_NOMINAL]),
            "event_meta": {
                "seq_type": "sustained",
                "eval_start_idx": 0,
                "true_onset_idx": 0,
                "scored_onset_idx": 0,
                "onset_idx": 0,
                "end_idx": 2,
            },
        }
        scores = [
            np.array([0.1, 0.2, 0.3, 0.6, 0.4, 0.7]),  # first hit in scored window [4:6] is idx 5 -> 0.1s from scored, 0.4s from true
            np.array([0.6, 0.7, 0.1]),                 # first hit at idx 0 -> 0.0s from both, no preceding score
        ]
        res = evaluate_scores_against_labels(scores, [seq_burn_in, seq_no_prev], threshold=0.5)
        self.assertEqual(len(res["per_sequence_delays"]), 2)
        d0, d1 = res["per_sequence_delays"]
        self.assertAlmostEqual(d0["delay_from_scored_onset_sec"], 0.1, places=6)
        self.assertAlmostEqual(d0["delay_from_true_onset_sec"], 0.4, places=6)
        self.assertIs(d0["pre_onset_above_threshold"], True)
        self.assertAlmostEqual(d1["delay_from_scored_onset_sec"], 0.0, places=6)
        self.assertAlmostEqual(d1["delay_from_true_onset_sec"], 0.0, places=6)
        self.assertIsNone(d1["pre_onset_above_threshold"])
        self.assertAlmostEqual(res["median_detection_delay_sec"], 0.05, places=6)
        self.assertAlmostEqual(res["median_delay_from_true_onset_sec"], 0.2, places=6)
        self.assertAlmostEqual(res["pre_onset_above_threshold_rate"], 1.0, places=6)
        # Mixed eval_start_idx (4 and 0): 4 sustained scored steps total, 3 >= 0.5 -> TPR = 0.75
        self.assertAlmostEqual(res["sustained_tpr"], 0.75, places=6)

        # Missing true_onset_idx with JSON-like Python list labels must recover from labels
        seq_legacy = {
            "dt": 0.1,
            "labels": seq_burn_in["labels"].tolist(),
            "event_meta": {k: v for k, v in seq_burn_in["event_meta"].items() if k != "true_onset_idx"},
        }
        res_legacy = evaluate_scores_against_labels([scores[0]], [seq_legacy], threshold=0.5)
        self.assertAlmostEqual(res_legacy["per_sequence_delays"][0]["delay_from_true_onset_sec"], 0.4, places=6)

    def test_cross_run_seed_disjointness_checks(self) -> None:
        # 1. No constraints -> both flags are None
        res_none = assert_disjoint_against_prior_runs([1001], 9)
        self.assertIsNone(res_none["excluded_base_seeds_verified"])
        self.assertIsNone(res_none["prior_runs_verified"])

        # 2. Excluded base seeds only -> excluded_base_seeds_verified is True, prior_runs_verified is None
        res_excl = assert_disjoint_against_prior_runs([1001], 9, excluded_base_seeds=[42, 7123])
        self.assertIs(res_excl["excluded_base_seeds_verified"], True)
        self.assertIsNone(res_excl["prior_runs_verified"])

        # 3. Excluded base seed overlap -> ValueError
        with self.assertRaises(ValueError):
            assert_disjoint_against_prior_runs([42, 1001], 9, excluded_base_seeds=[42, 7123])

        with tempfile.TemporaryDirectory() as td:
            bad_path = Path(td) / "bad.json"
            bad_path.write_text(json.dumps({"artifact": "other"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                assert_disjoint_against_prior_runs([1001], 9, prior_run_paths=[bad_path])

            incomplete_prior = Path(td) / "incomplete.json"
            incomplete_prior.write_text(
                json.dumps({
                    "artifact": "gnc-bench-expansion-s3-observable-event-benchmark",
                    "protocol": {"seeds": [42], "n_test": 9},
                    "per_seed": [{"base_seed": 42, "test_sequences": [{"seed": 12345}]}],
                }),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                assert_disjoint_against_prior_runs([1001], 9, prior_run_paths=[incomplete_prior])

            truncated_prior = Path(td) / "truncated.json"
            truncated_prior.write_text(
                json.dumps({
                    "artifact": "gnc-bench-expansion-s3-observable-event-benchmark",
                    "protocol": {"seeds": [42], "n_train": 6, "n_val": 9, "n_test": 9},
                    "per_seed": [{"base_seed": 42, "test_sequences": [{"seed": 12345}]}],
                }),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                assert_disjoint_against_prior_runs([1001], 9, prior_run_paths=[truncated_prior])

            valid_prior = Path(td) / "prior.json"
            valid_prior.write_text(
                json.dumps({
                    "artifact": "gnc-bench-expansion-s3-observable-event-benchmark",
                    "protocol": {"seeds": [42], "n_train": 6, "n_val": 3, "n_test": 3},
                    "per_seed": [{
                        "base_seed": 42,
                        "test_sequences": [{"seed": derive_sequence_seed("test", 42, i)} for i in range(3)],
                    }],
                }),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                assert_disjoint_against_prior_runs([42], 9, prior_run_paths=[valid_prior])

            res_ok = assert_disjoint_against_prior_runs([1001], 9, prior_run_paths=[valid_prior], excluded_base_seeds=[7123])
            self.assertIs(res_ok["excluded_base_seeds_verified"], True)
            self.assertIs(res_ok["prior_runs_verified"], True)

    def test_single_seed_uncertainty_is_none(self) -> None:
        s1 = summarize_metric([0.75])
        self.assertEqual(s1["n"], 1)
        self.assertAlmostEqual(s1["mean"], 0.75)
        self.assertIsNone(s1["std"])
        self.assertIsNone(s1["ci_95"])

    def test_historical_v2_overwrite_unconditionally_refused(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "research/python/event_benchmark.py"),
                "--output",
                str(REPO_ROOT / "research/results/gnc_bench_results.json"),
                "--overwrite",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("Unconditionally refusing", proc.stderr)


if __name__ == "__main__":
    unittest.main()
