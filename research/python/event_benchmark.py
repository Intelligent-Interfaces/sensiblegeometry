"""
Section 3: Observable-Sensor Forecasting-Residual Event Benchmark
=================================================================
Preregistered regime: label-free model training on nominal sequences,
with labeled validation threshold calibration (not fully unsupervised).

All models observe only causal observable sensor history:
    x_t = [pos_err_t, vel_err_t, wind_obs_t] in R^3
and forecast x_{t+1} before x_{t+1} arrives. Anomaly scores are computed
online from the causal EWMA of squared one-step forecast residuals.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_DIR = Path(__file__).resolve().parent
for p in (str(REPO_ROOT), str(PYTHON_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmark_suite import (
    bootstrap_ci,
    compare_endpoint_provenance,
    git_info,
    sha256_file,
)
from clifford_ltc import PyTorchCliffordLiquidNetwork

DEFAULT_OUT_DIR = REPO_ROOT / "research/results/paper5-architecture-validation/gnc_bench_expansion"
PROTECTED_HISTORICAL_PATHS = {
    (REPO_ROOT / "research/results/gnc_bench_results.json").resolve(),
}

LABEL_NOMINAL = 0
LABEL_TRANSIENT = 1
LABEL_SUSTAINED = 2


def derive_sequence_seed(split_name: str, base_seed: int, seq_idx: int) -> int:
    """Deterministic 128-bit seed keyed by (split_name, base_seed, seq_idx) for np.random.default_rng."""
    digest = hashlib.sha256(f"gnc-event-v2:{split_name}:{base_seed}:{seq_idx}".encode("utf-8")).digest()
    return int.from_bytes(digest[:16], "big")


def get_peak_rss_mb() -> float:
    """Return process peak resident set size in MiB (macOS reports bytes, Linux reports KiB)."""
    ru_maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system() == "Darwin":
        return round(ru_maxrss / (1024.0 * 1024.0), 3)
    return round(ru_maxrss / 1024.0, 3)


def assert_disjoint_event_splits(base_seeds: Sequence[int], seqs_per_split: int) -> None:
    """Verify train, validation, and test sequence seeds are strictly disjoint across all base seeds."""
    seen: set[int] = set()
    for base in base_seeds:
        for split_name in ("train", "val", "test"):
            for idx in range(seqs_per_split):
                seq_seed = derive_sequence_seed(split_name, base, idx)
                if seq_seed in seen:
                    raise ValueError(f"Duplicate sequence seed detected: {seq_seed}")
                seen.add(seq_seed)


def _derive_v1_sequence_seed(split_name: str, base_seed: int, seq_idx: int) -> int:
    """Legacy Pilot 1 32-bit seed derivation for cross-run disjointness checks."""
    digest = hashlib.sha256(f"gnc-event-v1:{split_name}:{base_seed}:{seq_idx}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def assert_disjoint_against_prior_runs(
    base_seeds: Sequence[int],
    seqs_per_split: int,
    prior_run_paths: Sequence[Path] = (),
    excluded_base_seeds: Sequence[int] = (),
) -> Dict[str, Any]:
    """Verify current base seeds and derived sequence seeds do not overlap excluded base seeds or validated prior run JSONs."""
    overlap_base = set(base_seeds) & set(excluded_base_seeds)
    if overlap_base:
        raise ValueError(f"Base seeds overlap excluded seeds: {sorted(overlap_base)}")

    current_seq_seeds: set[int] = set()
    for base in base_seeds:
        for split_name in ("train", "val", "test"):
            for idx in range(seqs_per_split):
                current_seq_seeds.add(derive_sequence_seed(split_name, base, idx))

    checked_runs: List[str] = []
    for p in prior_run_paths:
        rp = p.resolve()
        if not rp.exists():
            raise FileNotFoundError(f"Prior run file not found for seed-disjointness check: {rp}")
        data = json.loads(rp.read_text(encoding="utf-8"))
        if data.get("artifact") != "gnc-bench-expansion-s3-observable-event-benchmark":
            raise ValueError(f"Incompatible prior run artifact (unexpected artifact type): {rp}")
        proto = data.get("protocol", {})
        raw_prior_bases = proto.get("seeds")
        if not isinstance(raw_prior_bases, list) or not raw_prior_bases:
            raise ValueError(f"Incomplete prior run artifact (missing protocol.seeds): {rp}")
        prior_base_seeds = {int(s) for s in raw_prior_bases}
        overlap_prior_base = set(base_seeds) & prior_base_seeds
        if overlap_prior_base:
            raise ValueError(f"Base seeds overlap prior run {rp} base seeds: {sorted(overlap_prior_base)}")

        for count_key in ("n_train", "n_val", "n_test"):
            if count_key not in proto or not isinstance(proto[count_key], int) or proto[count_key] <= 0:
                raise ValueError(f"Incomplete prior run artifact (missing or invalid protocol.{count_key}): {rp}")
        n_train_p, n_val_p, n_test_p = int(proto["n_train"]), int(proto["n_val"]), int(proto["n_test"])

        per_seed_list = data.get("per_seed")
        if not isinstance(per_seed_list, list):
            raise ValueError(f"Incomplete prior run artifact (missing per_seed list): {rp}")
        per_seed_by_base = {int(rec["base_seed"]): rec for rec in per_seed_list if isinstance(rec, dict) and "base_seed" in rec}
        if set(per_seed_by_base.keys()) != prior_base_seeds:
            raise ValueError(f"Truncated or mismatched prior run artifact (per_seed bases != protocol.seeds): {rp}")

        prior_seeds: set[int] = set()
        for pb in prior_base_seeds:
            seqs = per_seed_by_base[pb].get("test_sequences")
            if not isinstance(seqs, list) or len(seqs) != n_test_p or any("seed" not in s for s in seqs):
                raise ValueError(f"Truncated prior run artifact (base_seed {pb} test_sequences != n_test): {rp}")
            saved_test_seeds = [int(s["seed"]) for s in seqs]
            expected_v1 = [_derive_v1_sequence_seed("test", pb, i) for i in range(n_test_p)]
            expected_v2 = [derive_sequence_seed("test", pb, i) for i in range(n_test_p)]
            if saved_test_seeds == expected_v1:
                deriv_fn = _derive_v1_sequence_seed
            elif saved_test_seeds == expected_v2:
                deriv_fn = derive_sequence_seed
            else:
                raise ValueError(f"Unrecognized or inconsistent test seed derivation in prior run {rp} (base_seed {pb})")
            prior_seeds.update(saved_test_seeds)
            for split_name, cnt in (("train", n_train_p), ("val", n_val_p), ("test", n_test_p)):
                for idx in range(cnt):
                    prior_seeds.add(deriv_fn(split_name, pb, idx))

        overlap_seq = current_seq_seeds & prior_seeds
        if overlap_seq:
            raise ValueError(f"Derived sequence seeds collide with prior run {rp}: {len(overlap_seq)} overlaps")
        checked_runs.append(str(rp))

    return {
        "excluded_base_seeds": [int(x) for x in excluded_base_seeds],
        "excluded_base_seeds_verified": True if excluded_base_seeds else None,
        "checked_prior_runs": checked_runs,
        "prior_runs_verified": True if checked_runs else None,
    }


def generate_observable_sequence(
    seed: int,
    seq_type: str,
    duration_sec: float = 4.0,
    dt: float = 0.02,
    burn_in_sec: float = 1.6,
) -> Dict[str, Any]:
    """
    Generate one independent observable-sensor sequence with a pre-roll burn-in
    window (`burn_in_sec`) and scored evaluation window (`duration_sec`).

    Event onsets are drawn uniformly over `[burn_in_sec - dur_sec, burn_in_sec + duration_sec)`
    so marginal event occupancy is uniform across the entire scored window
    `[eval_start_idx, n_steps)` (mitigating interior-window clock shortcuts).
    """
    if seq_type not in {"nominal", "transient", "sustained"}:
        raise ValueError(f"Unsupported seq_type: {seq_type}")

    rng = np.random.default_rng(seed)
    eval_start_idx = int(round(burn_in_sec / dt))
    eval_steps = int(round(duration_sec / dt))
    n_steps = eval_start_idx + eval_steps
    t = np.arange(n_steps, dtype=np.float64) * dt

    # Ambient AR(1) wind turbulence
    wind_true = np.zeros(n_steps, dtype=np.float64)
    phi = 0.92
    sigma_w = 0.35
    for k in range(1, n_steps):
        wind_true[k] = phi * wind_true[k - 1] + rng.normal(0.0, sigma_w)

    labels = np.full(n_steps, LABEL_NOMINAL, dtype=np.int64)
    event_meta: Dict[str, Any] = {
        "seq_type": seq_type,
        "eval_start_idx": eval_start_idx,
        "true_onset_idx": None,
        "scored_onset_idx": None,
        "onset_idx": None,
        "end_idx": None,
        "magnitude": 0.0,
    }

    if seq_type == "transient":
        dur_sec = float(rng.uniform(0.06, 0.20))
        dur_steps = max(2, int(round(dur_sec / dt)))
        onset_idx = int(rng.integers(eval_start_idx - dur_steps + 1, n_steps))
        end_idx = min(n_steps, onset_idx + dur_steps)
        eff_start = max(0, onset_idx)
        scored_onset = max(eval_start_idx, eff_start)
        mag = float(rng.uniform(0.8, 2.2) * rng.choice([-1.0, 1.0]))
        wind_true[eff_start:end_idx] += mag
        labels[eff_start:end_idx] = LABEL_TRANSIENT
        event_meta.update({
            "true_onset_idx": eff_start,
            "scored_onset_idx": scored_onset,
            "onset_idx": scored_onset,
            "end_idx": end_idx,
            "magnitude": mag,
        })
    elif seq_type == "sustained":
        dur_sec = float(rng.uniform(0.80, 1.40))
        dur_steps = max(10, int(round(dur_sec / dt)))
        onset_idx = int(rng.integers(eval_start_idx - dur_steps + 1, n_steps))
        end_idx = min(n_steps, onset_idx + dur_steps)
        eff_start = max(0, onset_idx)
        scored_onset = max(eval_start_idx, eff_start)
        mag = float(rng.uniform(0.7, 2.0) * rng.choice([-1.0, 1.0]))
        wind_true[eff_start:end_idx] += mag
        labels[eff_start:end_idx] = LABEL_SUSTAINED
        event_meta.update({
            "true_onset_idx": eff_start,
            "scored_onset_idx": scored_onset,
            "onset_idx": scored_onset,
            "end_idx": end_idx,
            "magnitude": mag,
        })

    # Coupled damped mechanical response to wind
    pos_err = np.zeros(n_steps, dtype=np.float64)
    vel_err = np.zeros(n_steps, dtype=np.float64)
    k_spring = 2.0
    c_damp = 1.4
    for k in range(1, n_steps):
        acc = -k_spring * pos_err[k - 1] - c_damp * vel_err[k - 1] + 0.8 * wind_true[k - 1]
        vel_err[k] = vel_err[k - 1] + dt * acc
        pos_err[k] = pos_err[k - 1] + dt * vel_err[k]

    # Noisy observable sensors x_t = [pos_err_obs, vel_err_obs, wind_obs]
    obs = np.stack(
        [
            pos_err + rng.normal(0.0, 0.15, size=n_steps),
            vel_err + rng.normal(0.0, 0.20, size=n_steps),
            wind_true + rng.normal(0.0, 0.25, size=n_steps),
        ],
        axis=-1,
    ).astype(np.float32)

    return {
        "seed": int(seed),
        "dt": float(dt),
        "t": t,
        "obs": obs,
        "labels": labels,
        "event_meta": event_meta,
    }


def build_split_sequences(
    base_seed: int,
    n_train: int = 6,
    n_val: int = 9,
    n_test: int = 9,
    duration_sec: float = 4.0,
    dt: float = 0.02,
) -> Dict[str, List[Dict[str, Any]]]:
    """Build independent train (nominal-only), val (balanced), and test (balanced) sequence lists."""
    assert_disjoint_event_splits([base_seed], max(n_train, n_val, n_test))
    cycle = ("nominal", "transient", "sustained")

    train_seqs = [
        generate_observable_sequence(derive_sequence_seed("train", base_seed, i), "nominal", duration_sec=duration_sec, dt=dt)
        for i in range(n_train)
    ]
    val_seqs = [
        generate_observable_sequence(derive_sequence_seed("val", base_seed, i), cycle[i % 3], duration_sec=duration_sec, dt=dt)
        for i in range(n_val)
    ]
    test_seqs = [
        generate_observable_sequence(derive_sequence_seed("test", base_seed, i), cycle[i % 3], duration_sec=duration_sec, dt=dt)
        for i in range(n_test)
    ]
    return {"train": train_seqs, "val": val_seqs, "test": test_seqs}


def fit_standardizer(train_seqs: Sequence[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
    """Fit channel-wise mean and std strictly on nominal training sequences."""
    stacked = np.concatenate([s["obs"] for s in train_seqs], axis=0).astype(np.float64)
    mean = np.mean(stacked, axis=0)
    std = np.std(stacked, axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def apply_standardizer(obs: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((obs - mean) / std).astype(np.float32)


def causal_ewma(values: np.ndarray, alpha: float = 0.2) -> np.ndarray:
    """Strictly causal exponentially weighted moving average."""
    out = np.empty_like(values, dtype=np.float64)
    if len(values) == 0:
        return out
    out[0] = float(values[0])
    for k in range(1, len(values)):
        out[k] = alpha * float(values[k]) + (1.0 - alpha) * out[k - 1]
    return out


class MLPForecaster(nn.Module):
    """Non-geometric 1-step observable-sensor forecaster (3 -> 16 -> 3)."""

    def __init__(self, hidden: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def obs_to_multivector(x_t: torch.Tensor) -> torch.Tensor:
    """Embed 3D observable vector into Cl(3,0) vector grades [e1, e2, e3] (indices 1, 2, 3)."""
    mv = torch.zeros((*x_t.shape[:-1], 8), dtype=x_t.dtype, device=x_t.device)
    mv[..., 1:4] = x_t
    return mv


def train_mlp_forecaster(
    model: MLPForecaster,
    train_obs: Sequence[np.ndarray],
    epochs: int,
    lr: float = 0.01,
) -> int:
    """Train MLPForecaster on nominal next-step prediction; returns exact optimizer step count."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    steps = 0
    model.train()
    for _ in range(epochs):
        for seq in train_obs:
            x = torch.from_numpy(seq[:-1])
            y = torch.from_numpy(seq[1:])
            opt.zero_grad()
            pred = model(x)
            loss = loss_fn(pred, y)
            loss.backward()
            opt.step()
            steps += 1
    return steps


def train_clifford_forecaster(
    model: PyTorchCliffordLiquidNetwork,
    train_obs: Sequence[np.ndarray],
    dt: float,
    epochs: int,
    lr: float = 0.01,
) -> int:
    """
    Train single-node PyTorchCliffordLiquidNetwork (16 active / 16 registered params)
    on nominal next-step prediction, matched 1 optimizer step per sequence per epoch
    to MLPForecaster.
    """
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    steps = 0
    model.train()
    for _ in range(epochs):
        for seq in train_obs:
            x = torch.from_numpy(seq[:-1])
            y = torch.from_numpy(seq[1:])
            state = torch.zeros((1, 1, 8), dtype=torch.float32)
            preds: List[torch.Tensor] = []
            for t_idx in range(len(x)):
                mv_in = obs_to_multivector(x[t_idx]).view(1, 1, 1, 8)
                state = model(mv_in, state, dt=dt)
                preds.append(state[0, 0, 1:4])
            pred_seq = torch.stack(preds, dim=0)
            opt.zero_grad()
            loss = loss_fn(pred_seq, y)
            loss.backward()
            opt.step()
            steps += 1
    return steps


def count_active_params_via_grad(model_name: str, model: nn.Module, dt: float = 0.02) -> Tuple[int, int]:
    """
    Count structurally active (nonzero-gradient) vs. registered scalar parameters
    for the evaluated readout using a freshly initialized copy and a linear
    random projection (point-independent of trained weight values).
    """
    registered = sum(p.numel() for p in model.parameters())
    torch.manual_seed(20261207)
    probe_vec = torch.tensor([0.7, -1.1, 0.5], dtype=torch.float32)
    if model_name == "MLPForecaster":
        probe_model = MLPForecaster(hidden=model.net[0].out_features)
        x = torch.tensor([[0.5, -0.3, 0.8]], dtype=torch.float32)
        out = probe_model(x)[0]
        loss = torch.sum(out * probe_vec)
    elif model_name == "CliffordLTCForecaster":
        probe_model = PyTorchCliffordLiquidNetwork(num_nodes=len(model.nodes), inputs_per_node=1)
        x = torch.tensor([0.5, -0.3, 0.8], dtype=torch.float32)
        mv_in = obs_to_multivector(x).view(1, 1, 1, 8)
        state = torch.tensor([[[0.2, -0.4, 0.3, 0.1, -0.2, 0.5, -0.1, 0.25]]], dtype=torch.float32)
        out_state = probe_model(mv_in, state, dt=dt)
        loss = torch.sum(out_state[0, 0, 1:4] * probe_vec)
    else:
        return 0, 0
    loss.backward()
    active = 0
    for p in probe_model.parameters():
        if p.grad is not None:
            active += int(torch.count_nonzero(p.grad != 0).item())
    return active, registered


def score_sequence_for_model(
    model_name: str,
    model: Any,
    std_obs: np.ndarray,
    dt: float,
    ewma_alpha: float = 0.2,
) -> np.ndarray:
    """
    Compute causal online anomaly score s_bar_t for t = 0..T-1.
    At t=0, no prior forecast exists so raw residual is 0.0.
    For t >= 1, forecast x_hat_t was produced strictly from x_{< t}.
    """
    n_steps = len(std_obs)
    if model_name == "ConstantScore":
        return np.zeros(n_steps, dtype=np.float64)

    if model_name == "TimeWindowControl":
        denom = max(1, n_steps - 1)
        t_norm = np.arange(n_steps, dtype=np.float64) / float(denom)
        # Peaks at sequence interior (t_norm = 0.5), capturing interior event-window timing
        return 1.0 - np.abs(2.0 * t_norm - 1.0)

    if model_name == "InputNormDetector":
        raw = np.sum(std_obs.astype(np.float64) ** 2, axis=-1)
        return causal_ewma(raw, alpha=ewma_alpha)

    raw = np.zeros(n_steps, dtype=np.float64)
    if model_name == "PersistenceForecaster":
        diffs = std_obs[1:].astype(np.float64) - std_obs[:-1].astype(np.float64)
        raw[1:] = np.sum(diffs ** 2, axis=-1)
        return causal_ewma(raw, alpha=ewma_alpha)

    if model_name == "MLPForecaster":
        model.eval()
        with torch.no_grad():
            x = torch.from_numpy(std_obs[:-1])
            preds = model(x).numpy().astype(np.float64)
        diffs = preds - std_obs[1:].astype(np.float64)
        raw[1:] = np.sum(diffs ** 2, axis=-1)
        return causal_ewma(raw, alpha=ewma_alpha)

    if model_name == "CliffordLTCForecaster":
        model.eval()
        state = torch.zeros((1, 1, 8), dtype=torch.float32)
        preds_list: List[np.ndarray] = []
        with torch.no_grad():
            for t_idx in range(n_steps - 1):
                mv_in = obs_to_multivector(torch.from_numpy(std_obs[t_idx])).view(1, 1, 1, 8)
                state = model(mv_in, state, dt=dt)
                preds_list.append(state[0, 0, 1:4].numpy())
        preds = np.stack(preds_list, axis=0).astype(np.float64)
        diffs = preds - std_obs[1:].astype(np.float64)
        raw[1:] = np.sum(diffs ** 2, axis=-1)
        return causal_ewma(raw, alpha=ewma_alpha)

    raise ValueError(f"Unknown model_name: {model_name}")


def calibrate_threshold(
    val_scores: np.ndarray,
    val_labels: np.ndarray,
    target_tpr: float = 0.80,
) -> Optional[float]:
    """
    Freeze scalar threshold on validation sustained-event samples to target
    `target_tpr` sensitivity. Returns None if no sustained samples exist.
    """
    pos_scores = val_scores[val_labels == LABEL_SUSTAINED]
    if len(pos_scores) == 0:
        return None
    return float(np.quantile(pos_scores, max(0.0, min(1.0, 1.0 - target_tpr))))


def compute_detection_delay(
    seq_scores: Sequence[np.ndarray],
    seqs: Sequence[Dict[str, Any]],
    threshold: Optional[float],
) -> Dict[str, Any]:
    """
    Compute online detection delay on sustained-shift sequences, assessed
    strictly within the scored evaluation window `[scored_onset_idx, end_idx)`.
    Reports delays relative to both `scored_onset_idx` and `true_onset_idx`,
    and records whether the score was already above threshold immediately
    before `scored_onset_idx` (`None` when no preceding score is available).
    """
    sustained_indices = [i for i, s in enumerate(seqs) if s["event_meta"]["seq_type"] == "sustained"]
    if not sustained_indices or threshold is None:
        return {
            "num_sustained_sequences": len(sustained_indices),
            "num_detected": 0,
            "missed_event_rate": None,
            "median_detection_delay_sec": None,
            "median_delay_from_true_onset_sec": None,
            "pre_onset_above_threshold_rate": None,
            "per_sequence_delays": [],
        }

    delays_scored_sec: List[float] = []
    delays_true_sec: List[float] = []
    pre_onset_flags: List[bool] = []
    per_seq_delays: List[Dict[str, Any]] = []
    missed = 0
    for idx in sustained_indices:
        meta = seqs[idx]["event_meta"]
        dt = float(seqs[idx]["dt"])
        scored_onset = int(meta["scored_onset_idx"] if meta.get("scored_onset_idx") is not None else meta["onset_idx"])
        if meta.get("true_onset_idx") is not None:
            true_onset: Optional[int] = int(meta["true_onset_idx"])
        else:
            raw_lbls = seqs[idx].get("labels")
            lbls = np.asarray(raw_lbls, dtype=np.int64) if raw_lbls is not None else None
            sus_pos = np.where(lbls == LABEL_SUSTAINED)[0] if lbls is not None else np.array([], dtype=np.int64)
            true_onset = int(sus_pos[0]) if len(sus_pos) > 0 else None
        end = int(meta["end_idx"])

        pre_above: Optional[bool] = None
        if scored_onset > 0:
            pre_above = bool(seq_scores[idx][scored_onset - 1] >= threshold)
            pre_onset_flags.append(pre_above)

        window_scores = seq_scores[idx][scored_onset:end]
        hits = np.where(window_scores >= threshold)[0]
        if len(hits) == 0:
            missed += 1
            per_seq_delays.append({
                "seq_index": idx,
                "true_onset_idx": true_onset,
                "scored_onset_idx": scored_onset,
                "detected_in_scored_window": False,
                "delay_from_scored_onset_sec": None,
                "delay_from_true_onset_sec": None,
                "pre_onset_above_threshold": pre_above,
            })
        else:
            first_hit_idx = scored_onset + int(hits[0])
            d_scored = float(first_hit_idx - scored_onset) * dt
            d_true: Optional[float] = float(first_hit_idx - true_onset) * dt if true_onset is not None else None
            delays_scored_sec.append(d_scored)
            if d_true is not None:
                delays_true_sec.append(d_true)
            per_seq_delays.append({
                "seq_index": idx,
                "true_onset_idx": true_onset,
                "scored_onset_idx": scored_onset,
                "detected_in_scored_window": True,
                "delay_from_scored_onset_sec": d_scored,
                "delay_from_true_onset_sec": d_true,
                "pre_onset_above_threshold": pre_above,
            })

    n_total = len(sustained_indices)
    return {
        "num_sustained_sequences": n_total,
        "num_detected": len(delays_scored_sec),
        "missed_event_rate": float(missed / n_total),
        "median_detection_delay_sec": float(np.median(delays_scored_sec)) if delays_scored_sec else None,
        "median_delay_from_true_onset_sec": float(np.median(delays_true_sec)) if delays_true_sec else None,
        "pre_onset_above_threshold_rate": float(np.mean(pre_onset_flags)) if pre_onset_flags else None,
        "per_sequence_delays": per_seq_delays,
    }


def exact_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    """Exact Mann-Whitney U ROC AUC with tie handling; returns None if either class is absent."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(np.sum(pos))
    n_neg = int(np.sum(neg))
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = scipy.stats.rankdata(y_score)
    sum_pos_ranks = float(np.sum(ranks[pos]))
    u = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def evaluate_scores_against_labels(
    seq_scores: Sequence[np.ndarray],
    seqs: Sequence[Dict[str, Any]],
    threshold: Optional[float],
) -> Dict[str, Any]:
    """Evaluate thresholded TPR/FAR, explicit-pair ROC AUCs, and online detection delay."""
    all_scores = np.concatenate(
        [sc[int(s["event_meta"].get("eval_start_idx", 0)):] for sc, s in zip(seq_scores, seqs)],
        axis=0,
    )
    all_labels = np.concatenate(
        [s["labels"][int(s["event_meta"].get("eval_start_idx", 0)):] for s in seqs],
        axis=0,
    )

    pos_mask = all_labels == LABEL_SUSTAINED
    nom_mask = all_labels == LABEL_NOMINAL
    trn_mask = all_labels == LABEL_TRANSIENT

    def _rate(mask: np.ndarray) -> Optional[float]:
        if threshold is None or not np.any(mask):
            return None
        return float(np.mean(all_scores[mask] >= threshold))

    # Explicit-pair ROC AUCs (exact Mann-Whitney U; None if either class absent)
    def _pair_auc(p_mask: np.ndarray, n_mask: np.ndarray) -> Optional[float]:
        if not np.any(p_mask) or not np.any(n_mask):
            return None
        pair_scores = np.concatenate([all_scores[p_mask], all_scores[n_mask]])
        pair_labels = np.concatenate([np.ones(int(np.sum(p_mask)), dtype=int), np.zeros(int(np.sum(n_mask)), dtype=int)])
        return exact_roc_auc(pair_labels, pair_scores)

    delay = compute_detection_delay(seq_scores, seqs, threshold)
    return {
        "threshold": threshold,
        "sustained_tpr": _rate(pos_mask),
        "nominal_far": _rate(nom_mask),
        "transient_far": _rate(trn_mask),
        "auc_sustained_vs_nominal": _pair_auc(pos_mask, nom_mask),
        "auc_sustained_vs_transient": _pair_auc(pos_mask, trn_mask),
        **delay,
    }


def summarize_metric(values: Sequence[Optional[float]]) -> Dict[str, Any]:
    """Summarize scalar metric across independent seeds; mark uncertainty unavailable when n < 2."""
    valid = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    n = len(valid)
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "ci_95": None}
    arr = np.array(valid, dtype=np.float64)
    if n < 2:
        return {"n": n, "mean": float(arr[0]), "std": None, "ci_95": None}
    return {
        "n": n,
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)),
        "ci_95": bootstrap_ci(arr, seed=42),
    }


def capture_provenance() -> Dict[str, Any]:
    spec_path = DEFAULT_OUT_DIR / "s3_protocol_spec.md"
    if not spec_path.exists():
        raise FileNotFoundError(f"Required preregistered protocol spec missing: {spec_path}")
    return {
        "git": git_info(),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "protocol_spec_sha256": sha256_file(spec_path),
        "benchmark_suite_sha256": sha256_file(PYTHON_DIR / "benchmark_suite.py"),
        "clifford_ltc_sha256": sha256_file(PYTHON_DIR / "clifford_ltc.py"),
        "python_version": sys.version,
        "dependencies": {
            "torch": torch.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "hardware": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Section 3/4 observable-sensor forecasting-residual event benchmark.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--n-train", type=int, default=6)
    parser.add_argument("--n-val", type=int, default=9)
    parser.add_argument("--n-test", type=int, default=9)
    parser.add_argument("--duration", type=float, default=4.0)
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--target-tpr", type=float, default=0.80)
    parser.add_argument("--exclude-runs", type=Path, nargs="*", default=[])
    parser.add_argument("--exclude-seeds", type=int, nargs="*", default=[])
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    assert_disjoint_event_splits(args.seeds, max(args.n_train, args.n_val, args.n_test))
    cross_run_check = assert_disjoint_against_prior_runs(
        args.seeds,
        max(args.n_train, args.n_val, args.n_test),
        prior_run_paths=args.exclude_runs,
        excluded_base_seeds=args.exclude_seeds,
    )

    if args.output is not None:
        out_path = args.output.resolve()
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out_path = (DEFAULT_OUT_DIR / f"s4_event_benchmark_{stamp}.json").resolve()

    if out_path in PROTECTED_HISTORICAL_PATHS:
        print(f"ERROR: Unconditionally refusing to overwrite protected historical artifact: {out_path}", file=sys.stderr)
        return 2
    if out_path.exists() and not args.overwrite:
        print(f"ERROR: Refusing to overwrite existing file: {out_path}", file=sys.stderr)
        return 2

    pre_prov = capture_provenance()
    t0 = time.perf_counter()
    model_names = [
        "ConstantScore",
        "TimeWindowControl",
        "InputNormDetector",
        "PersistenceForecaster",
        "MLPForecaster",
        "CliffordLTCForecaster",
    ]
    per_seed_results: List[Dict[str, Any]] = []

    for s in args.seeds:
        st = time.perf_counter()
        splits = build_split_sequences(
            s,
            n_train=args.n_train,
            n_val=args.n_val,
            n_test=args.n_test,
            duration_sec=args.duration,
            dt=args.dt,
        )
        mean, std = fit_standardizer(splits["train"])
        train_std = [apply_standardizer(seq["obs"], mean, std) for seq in splits["train"]]
        val_std = [apply_standardizer(seq["obs"], mean, std) for seq in splits["val"]]
        test_std = [apply_standardizer(seq["obs"], mean, std) for seq in splits["test"]]

        torch.manual_seed(70000 + s)
        np.random.seed(70000 + s)
        mlp = MLPForecaster(hidden=16)
        mlp_steps = train_mlp_forecaster(mlp, train_std, epochs=args.epochs, lr=0.01)

        torch.manual_seed(70000 + s)
        np.random.seed(70000 + s)
        cltc = PyTorchCliffordLiquidNetwork(num_nodes=1, inputs_per_node=1)
        cltc_steps = train_clifford_forecaster(cltc, train_std, dt=args.dt, epochs=args.epochs, lr=0.01)

        models: Dict[str, Any] = {
            "ConstantScore": None,
            "TimeWindowControl": None,
            "InputNormDetector": None,
            "PersistenceForecaster": None,
            "MLPForecaster": mlp,
            "CliffordLTCForecaster": cltc,
        }
        mlp_active, mlp_reg = count_active_params_via_grad("MLPForecaster", mlp, dt=args.dt)
        cltc_active, cltc_reg = count_active_params_via_grad("CliffordLTCForecaster", cltc, dt=args.dt)
        param_meta = {
            "ConstantScore": {"active_params": 0, "registered_params": 0, "optimizer_steps": 0},
            "TimeWindowControl": {"active_params": 0, "registered_params": 0, "optimizer_steps": 0},
            "InputNormDetector": {"active_params": 0, "registered_params": 0, "optimizer_steps": 0},
            "PersistenceForecaster": {"active_params": 0, "registered_params": 0, "optimizer_steps": 0},
            "MLPForecaster": {
                "active_params": mlp_active,
                "registered_params": mlp_reg,
                "optimizer_steps": mlp_steps,
            },
            "CliffordLTCForecaster": {
                "active_params": cltc_active,
                "registered_params": cltc_reg,
                "optimizer_steps": cltc_steps,
            },
        }

        seed_models: Dict[str, Any] = {}
        val_labels_all = np.concatenate(
            [seq["labels"][int(seq["event_meta"].get("eval_start_idx", 0)):] for seq in splits["val"]],
            axis=0,
        )
        per_model_test_scores: Dict[str, List[np.ndarray]] = {}
        for name in model_names:
            val_scores_list = [score_sequence_for_model(name, models[name], obs, dt=args.dt) for obs in val_std]
            val_scores_all = np.concatenate(
                [sc[int(seq["event_meta"].get("eval_start_idx", 0)):] for sc, seq in zip(val_scores_list, splits["val"])],
                axis=0,
            )
            thr = calibrate_threshold(val_scores_all, val_labels_all, target_tpr=args.target_tpr)
            test_scores_list = [score_sequence_for_model(name, models[name], obs, dt=args.dt) for obs in test_std]
            per_model_test_scores[name] = test_scores_list
            metrics = evaluate_scores_against_labels(test_scores_list, splits["test"], threshold=thr)
            seed_models[name] = {**param_meta[name], **metrics}

        test_seq_records: List[Dict[str, Any]] = []
        for idx, seq in enumerate(splits["test"]):
            test_seq_records.append({
                "seed": seq["seed"],
                "dt": seq["dt"],
                "event_meta": seq["event_meta"],
                "labels": [int(x) for x in seq["labels"].tolist()],
                "model_scores": {
                    name: [float(v) for v in per_model_test_scores[name][idx].tolist()]
                    for name in model_names
                },
            })

        wall_s = round(time.perf_counter() - st, 3)
        print(
            f"  Seed {s} ({wall_s}s): "
            + ", ".join(
                f"{m}: AUC(S/N)={seed_models[m]['auc_sustained_vs_nominal']:.3f}"
                if seed_models[m]["auc_sustained_vs_nominal"] is not None
                else f"{m}: AUC(S/N)=None"
                for m in model_names
            )
        )
        per_seed_results.append({
            "base_seed": s,
            "wall_seconds": wall_s,
            "models": seed_models,
            "test_sequences": test_seq_records,
        })

    summary: Dict[str, Any] = {}
    for name in model_names:
        summary[name] = {
            "active_params": per_seed_results[0]["models"][name]["active_params"],
            "registered_params": per_seed_results[0]["models"][name]["registered_params"],
            "optimizer_steps": per_seed_results[0]["models"][name]["optimizer_steps"],
            "auc_sustained_vs_nominal": summarize_metric([r["models"][name]["auc_sustained_vs_nominal"] for r in per_seed_results]),
            "auc_sustained_vs_transient": summarize_metric([r["models"][name]["auc_sustained_vs_transient"] for r in per_seed_results]),
            "sustained_tpr": summarize_metric([r["models"][name]["sustained_tpr"] for r in per_seed_results]),
            "nominal_far": summarize_metric([r["models"][name]["nominal_far"] for r in per_seed_results]),
            "transient_far": summarize_metric([r["models"][name]["transient_far"] for r in per_seed_results]),
            "missed_event_rate": summarize_metric([r["models"][name]["missed_event_rate"] for r in per_seed_results]),
            "median_detection_delay_sec": summarize_metric([r["models"][name]["median_detection_delay_sec"] for r in per_seed_results]),
            "median_delay_from_true_onset_sec": summarize_metric([r["models"][name]["median_delay_from_true_onset_sec"] for r in per_seed_results]),
            "pre_onset_above_threshold_rate": summarize_metric([r["models"][name]["pre_onset_above_threshold_rate"] for r in per_seed_results]),
        }

    post_prov = capture_provenance()
    report = {
        "artifact": "gnc-bench-expansion-s3-observable-event-benchmark",
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "pre_run_provenance": pre_prov,
        "post_run_provenance": post_prov,
        "endpoint_provenance_matched": compare_endpoint_provenance(pre_prov, post_prov),
        "protocol": {
            "regime": "forecasting-residual detection (label-free model training, labeled validation threshold calibration)",
            "scope_note": "Synthetic observable-sensor benchmark; not evidence of real-world turbine, UAV, or closed-loop performance",
            "seeds": args.seeds,
            "epochs": args.epochs,
            "n_train": args.n_train,
            "n_val": args.n_val,
            "n_test": args.n_test,
            "duration_sec": args.duration,
            "dt": args.dt,
            "target_val_tpr": args.target_tpr,
            "cross_run_seed_check": cross_run_check,
            "total_wall_seconds": round(time.perf_counter() - t0, 3),
            "peak_rss_mb": get_peak_rss_mb(),
        },
        "summary": summary,
        "per_seed": per_seed_results,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
