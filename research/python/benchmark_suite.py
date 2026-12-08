"""
GNC-Bench Synthetic Sequence Benchmark Suite v3 (Rehabilitated Protocol)
========================================================================
Evaluates synthetic tracking MSE and injected event-window discrimination
(class 1: transient pulse vs. class 2: sustained step) across PID, MLP,
NeuralODE, and CliffordLTC models on synthetic AR(1) low-pass noise sequences.

Important scope boundaries:
  - Sequences are synthetic low-pass filtered noise with injected event windows
    and temporal-gradient proxy features (NOT ERA5 data, NOT physical Dryden
    turbulence, NOT spatial vorticity/divergence, and NOT closed-loop physical
    turbine performance).
  - Each seed uses three strictly disjoint sequences: train, validation, and
    untouched test. Event-detection thresholds are chosen on validation only
    and applied frozen to test.
  - Undefined metrics (e.g., missing event class) return None rather than a
    success-shaped zero.
  - Historical v2 artifact (research/results/gnc_bench_results.json) is
    protected from accidental overwrite.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import resource
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_DIR = Path(__file__).resolve().parent
for p in (str(REPO_ROOT), str(PYTHON_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from clifford_ltc import PyTorchCliffordLiquidNetwork, clifford_product
from dataset_loaders import SyntheticWindSequenceGenerator, encode_drone_multivector

HISTORICAL_V2_PATH = (REPO_ROOT / "research/results/gnc_bench_results.json").resolve()
DEFAULT_OUTPUT_BASE = REPO_ROOT / "research/results/paper5-architecture-validation/gnc_bench_v3"
NUM_NODES = 7
TARGET_TPRS = [50, 80, 90, 95]


# ── Provenance & Path Helpers ────────────────────────────────────────────────

def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_porcelain_lines(raw_stdout: str) -> List[str]:
    """Preserve exact two-character git status --porcelain prefixes (including leading spaces)."""
    return [line.rstrip("\r\n") for line in raw_stdout.splitlines() if line.rstrip("\r\n")]


def git_info() -> Dict[str, Any]:
    candidates: List[str] = []
    which_git = shutil.which("git")
    if which_git:
        candidates.append(which_git)
    if platform.system() == "Darwin":
        xcode_git = "/Library/Developer/CommandLineTools/usr/bin/git"
        if Path(xcode_git).exists() and xcode_git not in candidates:
            candidates.append(xcode_git)
    for git_bin in candidates:
        try:
            commit = subprocess.check_output(
                [git_bin, "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            dirty_raw = subprocess.check_output(
                [git_bin, "-C", str(REPO_ROOT), "status", "--porcelain"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            dirty_lines = parse_porcelain_lines(dirty_raw)
            return {
                "commit": commit,
                "working_tree_clean": len(dirty_lines) == 0,
                "dirty_files": dirty_lines,
            }
        except (OSError, subprocess.CalledProcessError):
            continue
    return {"commit": "unknown", "working_tree_clean": None, "dirty_files": None}


def capture_code_provenance() -> Dict[str, Any]:
    return {
        "git": git_info(),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "dataset_loader_sha256": sha256_file(PYTHON_DIR / "dataset_loaders.py"),
        "clifford_ltc_sha256": sha256_file(PYTHON_DIR / "clifford_ltc.py"),
    }


def compare_endpoint_provenance(pre: Dict[str, Any], post: Dict[str, Any]) -> Optional[bool]:
    """
    Compare pre-run and post-run provenance snapshots (commit, porcelain status,
    and hashed source files). Returns None if Git metadata is unavailable in
    either snapshot so missing Git never reports a false match.
    """
    pre_git = pre.get("git", {})
    post_git = post.get("git", {})
    if (
        pre_git.get("commit") in (None, "unknown")
        or post_git.get("commit") in (None, "unknown")
        or pre_git.get("dirty_files") is None
        or post_git.get("dirty_files") is None
    ):
        return None
    sha_keys = {k for k in pre if k.endswith("_sha256")} | {k for k in post if k.endswith("_sha256")}
    return bool(
        pre_git == post_git
        and all(
            pre.get(k) is not None
            and post.get(k) is not None
            and pre.get(k) == post.get(k)
            for k in sha_keys
        )
    )


def resolve_device(requested: str = "cpu") -> torch.device:
    req = requested.lower()
    if req == "cpu":
        return torch.device("cpu")
    if req == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("Requested device 'mps' is not available in this environment.")
        return torch.device("mps")
    if req == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested device 'cuda' is not available in this environment.")
        return torch.device("cuda")
    if req == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    raise ValueError(f"Unsupported device '{requested}'; choose cpu, mps, cuda, or auto.")


def resolve_output_path(output_dir: Optional[Path], overwrite: bool = False) -> Path:
    """Resolve results.json path inside output_dir and guard against collisions."""
    if output_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out_dir = (DEFAULT_OUTPUT_BASE / f"run_{stamp}").resolve()
    else:
        out_dir = output_dir.resolve()

    if out_dir == HISTORICAL_V2_PATH or out_dir == HISTORICAL_V2_PATH.parent:
        raise ValueError(
            f"Refusing to write inside historical v2 directory ({HISTORICAL_V2_PATH.parent}); "
            "specify a dedicated run subdirectory."
        )

    out_file = (out_dir / "results.json").resolve()
    if out_file == HISTORICAL_V2_PATH:
        raise ValueError(f"Refusing to overwrite protected historical v2 artifact: {HISTORICAL_V2_PATH}")
    if out_file.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing output file: {out_file}. "
            "Pass a distinct --output-dir or explicitly specify --overwrite."
        )
    return out_file


# ── Deterministic Split Mapping ──────────────────────────────────────────────

def split_seeds(base_seed: int) -> Dict[str, int]:
    """Deterministic, non-overlapping split seed mapping for base_seed in [0, 9999]."""
    if base_seed < 0 or base_seed >= 10000:
        raise ValueError(f"base_seed must be in [0, 9999] to guarantee disjoint splits; got {base_seed}")
    return {
        "train": 10000 + base_seed,
        "val": 20000 + base_seed,
        "test": 30000 + base_seed,
    }


def assert_disjoint_splits(seed_list: List[int]) -> None:
    seen = set()
    for s in seed_list:
        for split_name, split_seed in split_seeds(s).items():
            if split_seed in seen:
                raise ValueError(f"Overlapping split seed {split_seed} for base_seed={s}, split={split_name}")
            seen.add(split_seed)


# ── Models ───────────────────────────────────────────────────────────────────

class ZeroPredictor:
    """Trivial zero-output baseline (0 parameters; exposes target-dependent error separation)."""

    def forward(self, shape_t: int) -> np.ndarray:
        return np.zeros((shape_t, 3), dtype=np.float64)


class NaivePIDController:
    """Classical PD baseline (2 tuned scalar gains; 0 learned parameters)."""

    def __init__(self, Kp: float = 4.0, Kd: float = 0.8):
        self.Kp = Kp
        self.Kd = Kd
        self.prev_err = np.zeros(3, dtype=np.float64)

    def forward(self, pos_err: np.ndarray, dt: float = 0.005) -> np.ndarray:
        deriv = (pos_err - self.prev_err) / max(dt, 1e-6)
        self.prev_err = pos_err.copy()
        return self.Kp * pos_err + self.Kd * deriv

    def reset(self) -> None:
        self.prev_err = np.zeros(3, dtype=np.float64)


class StandardMLPController(nn.Module):
    """Dense feedforward MLP baseline."""

    def __init__(self, in_dim: int = 8, hidden_dim: int = 32, out_dim: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class NeuralODEController(nn.Module):
    """Euler-stepped continuous-time Neural ODE baseline."""

    def __init__(self, in_dim: int = 8, hidden_dim: int = 32, out_dim: int = 3, tau: float = 1.0):
        super().__init__()
        self.tau = tau
        self.fc_in = nn.Linear(in_dim, hidden_dim)
        self.fc_hidden = nn.Linear(hidden_dim, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor, state: torch.Tensor, dt: float = 0.005) -> Tuple[torch.Tensor, torch.Tensor]:
        h = torch.relu(self.fc_in(x))
        h = torch.relu(self.fc_hidden(h))
        decay = -state / self.tau
        new_state = state + (decay + h) * dt
        out = self.fc_out(new_state)
        return out, new_state


# ── Dataset Generation ───────────────────────────────────────────────────────

def generate_synthetic_dataset(
    seed: int,
    duration_sec: float = 2.5,
    sample_rate: float = 200.0,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Generate synthetic AR(1) sequence, 8D multivector inputs, and synthetic target."""
    gen = SyntheticWindSequenceGenerator(sample_rate=sample_rate, seed=seed)
    data = gen.generate_sequence(duration_sec=duration_sec)
    T = len(data["time"])

    mv_list = []
    target_list = []
    Kp = 4.0

    for t in range(T):
        wind_t = data["wind"][t]
        biv_t = data["temporal_grad_bivector_proxy"][t]
        tri_t = float(data["temporal_grad_sum_proxy"][t])
        time_t = float(data["time"][t])

        pos_err = np.array(
            [
                math.sin(0.5 * time_t),
                0.2 * math.cos(0.5 * time_t),
                -0.1 * math.sin(0.5 * time_t),
            ],
            dtype=np.float64,
        )
        target = -Kp * pos_err + 0.5 * wind_t
        mv = encode_drone_multivector(pos_err, (biv_t[0], biv_t[1], biv_t[2]), tri_t)
        mv_list.append(mv)
        target_list.append(target)

    mv_np = np.asarray(mv_list, dtype=np.float32)
    target_np = np.asarray(target_list, dtype=np.float32)
    return data, mv_np, target_np


# ── Training ─────────────────────────────────────────────────────────────────

def train_mlp(
    model: StandardMLPController,
    mv_np: np.ndarray,
    target_np: np.ndarray,
    device: torch.device,
    epochs: int = 100,
    lr: float = 0.01,
) -> StandardMLPController:
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    inp = torch.from_numpy(mv_np).to(device)
    tgt = torch.from_numpy(target_np).to(device)
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        pred = model(inp)
        loss = F.mse_loss(pred, tgt)
        loss.backward()
        optimizer.step()
    model.eval()
    return model


def train_node(
    model: NeuralODEController,
    mv_np: np.ndarray,
    target_np: np.ndarray,
    device: torch.device,
    epochs: int = 100,
    lr: float = 0.01,
    chunk_size: int = 100,
    dt: float = 0.005,
) -> NeuralODEController:
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    T = mv_np.shape[0]
    inp = torch.from_numpy(mv_np).unsqueeze(1).to(device)
    tgt = torch.from_numpy(target_np).unsqueeze(1).to(device)
    model.train()
    for _ in range(epochs):
        state = torch.zeros(1, 32, device=device)
        for chunk_start in range(0, T, chunk_size):
            chunk_end = min(chunk_start + chunk_size, T)
            optimizer.zero_grad()
            total_loss = torch.tensor(0.0, device=device)
            for t in range(chunk_start, chunk_end):
                out, state = model(inp[t], state, dt=dt)
                total_loss = total_loss + F.mse_loss(out, tgt[t])
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            state = state.detach()
    model.eval()
    return model


def train_clifford(
    model: PyTorchCliffordLiquidNetwork,
    mv_np: np.ndarray,
    target_np: np.ndarray,
    device: torch.device,
    epochs: int = 100,
    lr: float = 0.01,
    chunk_size: int = 100,
    dt: float = 0.005,
) -> PyTorchCliffordLiquidNetwork:
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    T = mv_np.shape[0]
    n_nodes = model.num_nodes

    mv_expanded = np.tile(mv_np[:, np.newaxis, np.newaxis, :], (1, n_nodes, 1, 1))
    inp_tensor = torch.from_numpy(mv_expanded).unsqueeze(1).to(device)
    tgt_tensor = torch.from_numpy(target_np).unsqueeze(1).to(device)

    model.train()
    for _ in range(epochs):
        states = torch.zeros(1, n_nodes, 8, device=device)
        for chunk_start in range(0, T, chunk_size):
            chunk_end = min(chunk_start + chunk_size, T)
            optimizer.zero_grad()
            total_loss = torch.tensor(0.0, device=device)
            for t in range(chunk_start, chunk_end):
                states = model(inp_tensor[t], states, dt=dt)
                pred_vec = states[:, 0, 1:4]
                total_loss = total_loss + F.mse_loss(pred_vec, tgt_tensor[t])
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            states = states.detach()
    model.eval()
    return model


# ── Evaluation & Leakage-Free Metrics ────────────────────────────────────────

def evaluate_model_on_sequence(
    model_name: str,
    model: Any,
    data: Dict[str, np.ndarray],
    mv_np: np.ndarray,
    target_np: np.ndarray,
    device: torch.device,
    dt: float = 0.005,
) -> Dict[str, np.ndarray]:
    """Reset recurrent state and evaluate model on a single sequence."""
    T = mv_np.shape[0]
    labels = data["labels"]
    errors = np.zeros(T, dtype=np.float64)

    if model_name == "Zero":
        pred = model.forward(T)
        errors = np.mean((pred - target_np) ** 2, axis=1).astype(np.float64)
    elif model_name == "PID":
        model.reset()
        for t in range(T):
            pos_err = mv_np[t, 1:4].astype(np.float64)
            out = model.forward(pos_err, dt=dt)
            errors[t] = float(np.mean((out - target_np[t]) ** 2))
    elif model_name == "MLP":
        with torch.no_grad():
            inp = torch.from_numpy(mv_np).to(device)
            pred = model(inp).cpu().numpy()
            errors = np.mean((pred - target_np) ** 2, axis=1).astype(np.float64)
    elif model_name == "NeuralODE":
        with torch.no_grad():
            state = torch.zeros(1, 32, device=device)
            for t in range(T):
                inp = torch.from_numpy(mv_np[t : t + 1]).to(device)
                out, state = model(inp, state, dt=dt)
                errors[t] = float(np.mean((out.cpu().numpy().squeeze() - target_np[t]) ** 2))
    else:
        with torch.no_grad():
            n_nodes = model.num_nodes
            mv_expanded = np.tile(mv_np[:, np.newaxis, np.newaxis, :], (1, n_nodes, 1, 1))
            inp_all = torch.from_numpy(mv_expanded).unsqueeze(1).to(device)
            states = torch.zeros(1, n_nodes, 8, device=device)
            for t in range(T):
                states = model(inp_all[t], states, dt=dt)
                pred_vec = states[:, 0, 1:4].cpu().numpy().squeeze()
                errors[t] = float(np.mean((pred_vec - target_np[t]) ** 2))

    return {"errors": errors, "labels": labels}


def compute_roc_curve(errors: np.ndarray, labels: np.ndarray) -> Dict[str, Any]:
    """
    Compute exact ROC curve and exact Mann-Whitney U AUC separating class 2
    (positive: sustained step) from class 1 (negative: transient pulse) using
    all unique score thresholds in descending order. Returns defined=False and
    auc=None when either class is absent.
    """
    neg_mask = labels == 1
    pos_mask = labels == 2
    neg_count = int(np.sum(neg_mask))
    pos_count = int(np.sum(pos_mask))

    if neg_count == 0 or pos_count == 0:
        return {
            "defined": False,
            "reason": f"Missing event class (class_1_count={neg_count}, class_2_count={pos_count})",
            "far": [],
            "tpr": [],
            "auc": None,
        }

    neg_scores = np.asarray(errors[neg_mask], dtype=np.float64)
    pos_scores = np.asarray(errors[pos_mask], dtype=np.float64)

    # Exact Mann-Whitney U AUC using average ranks for ties
    combined = np.concatenate([pos_scores, neg_scores])
    ranks = stats.rankdata(combined, method="average")
    pos_rank_sum = float(np.sum(ranks[:pos_count]))
    auc = (pos_rank_sum - pos_count * (pos_count + 1) / 2.0) / (pos_count * neg_count)

    # Exact ROC curve points at descending unique thresholds (strictly monotone FPR & TPR)
    uniq = np.unique(combined)[::-1]
    far_list = [0.0]
    tpr_list = [0.0]
    for th in uniq:
        far_list.append(float(np.sum(neg_scores >= th) / neg_count * 100.0))
        tpr_list.append(float(np.sum(pos_scores >= th) / pos_count * 100.0))

    return {
        "defined": True,
        "reason": None,
        "far": far_list,
        "tpr": tpr_list,
        "auc": float(auc),
    }


def fit_validation_thresholds(
    val_errors: np.ndarray,
    val_labels: np.ndarray,
    target_tprs: List[int] = TARGET_TPRS,
) -> Dict[str, Optional[float]]:
    """Select event-detection thresholds on validation class-2 errors ONLY."""
    pos_mask = val_labels == 2
    if int(np.sum(pos_mask)) == 0:
        return {f"tpr_{t}pct": None for t in target_tprs}
    pos_errors = val_errors[pos_mask]
    return {
        f"tpr_{t}pct": float(np.percentile(pos_errors, 100.0 - float(t)))
        for t in target_tprs
    }


def evaluate_frozen_thresholds(
    test_errors: np.ndarray,
    test_labels: np.ndarray,
    frozen_thresholds: Dict[str, Optional[float]],
) -> Dict[str, Dict[str, Optional[float]]]:
    """Apply validation-fitted frozen thresholds to untouched test errors."""
    neg_mask = test_labels == 1
    pos_mask = test_labels == 2
    neg_count = int(np.sum(neg_mask))
    pos_count = int(np.sum(pos_mask))

    out: Dict[str, Dict[str, Optional[float]]] = {}
    for key, th in frozen_thresholds.items():
        if th is None or neg_count == 0 or pos_count == 0:
            out[key] = {
                "threshold": th,
                "test_far_pct": None,
                "test_tpr_pct": None,
            }
        else:
            test_far = float(np.sum(test_errors[neg_mask] > th) / neg_count * 100.0)
            test_tpr = float(np.sum(test_errors[pos_mask] > th) / pos_count * 100.0)
            out[key] = {
                "threshold": float(th),
                "test_far_pct": test_far,
                "test_tpr_pct": test_tpr,
            }
    return out


def bootstrap_ci(
    values: np.ndarray,
    n_resamples: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> Optional[List[float]]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return None
    rng = np.random.RandomState(seed)
    boot_means = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        sample = rng.choice(arr, size=arr.size, replace=True)
        boot_means[i] = float(np.mean(sample))
    alpha = (1.0 - ci) / 2.0
    return [
        float(np.percentile(boot_means, alpha * 100.0)),
        float(np.percentile(boot_means, (1.0 - alpha) * 100.0)),
    ]


# ── Single-Seed Execution ────────────────────────────────────────────────────

def run_single_seed(
    base_seed: int,
    device: torch.device,
    train_epochs: int = 100,
    train_duration_sec: float = 2.5,
    val_duration_sec: float = 2.5,
    test_duration_sec: float = 5.0,
) -> Dict[str, Any]:
    seeds = split_seeds(base_seed)
    t0 = time.perf_counter()

    _, mv_train, tgt_train = generate_synthetic_dataset(seeds["train"], duration_sec=train_duration_sec)
    data_val, mv_val, tgt_val = generate_synthetic_dataset(seeds["val"], duration_sec=val_duration_sec)
    data_test, mv_test, tgt_test = generate_synthetic_dataset(seeds["test"], duration_sec=test_duration_sec)

    zero_pred = ZeroPredictor()
    pid = NaivePIDController(Kp=4.0, Kd=0.8)

    torch.manual_seed(40000 + base_seed)
    np.random.seed(40000 + base_seed)
    mlp = StandardMLPController(in_dim=8, hidden_dim=32, out_dim=3)
    train_mlp(mlp, mv_train, tgt_train, device=device, epochs=train_epochs)

    torch.manual_seed(50000 + base_seed)
    np.random.seed(50000 + base_seed)
    node = NeuralODEController(in_dim=8, hidden_dim=32, out_dim=3)
    train_node(node, mv_train, tgt_train, device=device, epochs=train_epochs)

    torch.manual_seed(60000 + base_seed)
    np.random.seed(60000 + base_seed)
    clifford = PyTorchCliffordLiquidNetwork(num_nodes=NUM_NODES, inputs_per_node=1)
    train_clifford(clifford, mv_train, tgt_train, device=device, epochs=train_epochs)

    models = {
        "Zero": zero_pred,
        "PID": pid,
        "MLP": mlp,
        "NeuralODE": node,
        "CliffordLTC": clifford,
    }

    per_model: Dict[str, Any] = {}
    for name, m in models.items():
        val_eval = evaluate_model_on_sequence(name, m, data_val, mv_val, tgt_val, device=device)
        test_eval = evaluate_model_on_sequence(name, m, data_test, mv_test, tgt_test, device=device)

        frozen_th = fit_validation_thresholds(val_eval["errors"], val_eval["labels"])
        frozen_metrics = evaluate_frozen_thresholds(test_eval["errors"], test_eval["labels"], frozen_th)
        test_roc = compute_roc_curve(test_eval["errors"], test_eval["labels"])

        per_model[name] = {
            "val_mse": float(np.mean(val_eval["errors"])),
            "test_mse": float(np.mean(test_eval["errors"])),
            "test_roc_auc": test_roc["auc"],
            "test_roc_defined": test_roc["defined"],
            "frozen_threshold_eval": frozen_metrics,
        }

    return {
        "base_seed": base_seed,
        "split_seeds": seeds,
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "models": per_model,
    }


def run_benchmark(
    seeds: List[int],
    train_epochs: int,
    device_name: str,
    output_dir: Optional[Path],
    overwrite: bool = False,
    train_duration_sec: float = 2.5,
    val_duration_sec: float = 2.5,
    test_duration_sec: float = 5.0,
) -> Tuple[Dict[str, Any], Path]:
    assert_disjoint_splits(seeds)
    out_file = resolve_output_path(output_dir, overwrite=overwrite)
    device = resolve_device(device_name)

    # Capture code provenance BEFORE execution so hashes/HEAD describe executed code
    pre_provenance = capture_code_provenance()

    t_start = time.perf_counter()
    per_seed_results: List[Dict[str, Any]] = []
    for s in seeds:
        print(f"--- Seed {s} (epochs={train_epochs}, device={device}) ---")
        res = run_single_seed(
            base_seed=s,
            device=device,
            train_epochs=train_epochs,
            train_duration_sec=train_duration_sec,
            val_duration_sec=val_duration_sec,
            test_duration_sec=test_duration_sec,
        )
        per_seed_results.append(res)
        print(f"  Seed {s} completed in {res['wall_seconds']}s")

    total_wall = round(time.perf_counter() - t_start, 3)
    max_rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system() != "Darwin":
        max_rss_bytes *= 1024  # Linux ru_maxrss is in KiB; macOS is in bytes

    model_names = ["Zero", "PID", "MLP", "NeuralODE", "CliffordLTC"]
    n_train_steps = int(round(train_duration_sec * 200.0))
    chunks_per_epoch = int(math.ceil(n_train_steps / 100.0))
    registered_params = {
        "Zero": 0,
        "PID": 2,
        "MLP": int(sum(p.numel() for p in StandardMLPController().parameters())),
        "NeuralODE": int(sum(p.numel() for p in NeuralODEController().parameters())),
        "CliffordLTC": int(sum(p.numel() for p in PyTorchCliffordLiquidNetwork(NUM_NODES, 1).parameters())),
    }
    # CliffordLTC evaluation/loss reads node 0 only (16 active params of 112 registered across 7 nodes)
    active_params = {
        "Zero": 0,
        "PID": 2,
        "MLP": registered_params["MLP"],
        "NeuralODE": registered_params["NeuralODE"],
        "CliffordLTC": int(sum(p.numel() for p in PyTorchCliffordLiquidNetwork(1, 1).parameters())),
    }
    optimizer_steps = {
        "Zero": 0,
        "PID": 0,
        "MLP": int(train_epochs),
        "NeuralODE": int(train_epochs * chunks_per_epoch),
        "CliffordLTC": int(train_epochs * chunks_per_epoch),
    }

    aggregated: Dict[str, Any] = {}
    clf_mses = np.array([r["models"]["CliffordLTC"]["test_mse"] for r in per_seed_results], dtype=np.float64)

    for m in model_names:
        test_mses = np.array([r["models"][m]["test_mse"] for r in per_seed_results], dtype=np.float64)
        aucs = [r["models"][m]["test_roc_auc"] for r in per_seed_results if r["models"][m]["test_roc_auc"] is not None]
        far90 = [
            r["models"][m]["frozen_threshold_eval"]["tpr_90pct"]["test_far_pct"]
            for r in per_seed_results
            if r["models"][m]["frozen_threshold_eval"]["tpr_90pct"]["test_far_pct"] is not None
        ]
        tpr90 = [
            r["models"][m]["frozen_threshold_eval"]["tpr_90pct"]["test_tpr_pct"]
            for r in per_seed_results
            if r["models"][m]["frozen_threshold_eval"]["tpr_90pct"]["test_tpr_pct"] is not None
        ]

        paired_diff = test_mses - clf_mses
        if m != "CliffordLTC" and len(seeds) >= 2:
            t_stat, p_val = stats.ttest_rel(test_mses, clf_mses)
            paired_t = float(t_stat) if not math.isnan(float(t_stat)) else None
            paired_p = float(p_val) if not math.isnan(float(p_val)) else None
        else:
            paired_t, paired_p = None, None

        aggregated[m] = {
            "registered_params": registered_params[m],
            "active_params": active_params[m],
            "optimizer_steps": optimizer_steps[m],
            "test_mse_mean": float(np.mean(test_mses)),
            "test_mse_std": float(np.std(test_mses, ddof=1)) if len(seeds) > 1 else None,
            "test_mse_bootstrap_ci_95": bootstrap_ci(test_mses, seed=42),
            "test_roc_auc_mean": float(np.mean(aucs)) if aucs else None,
            "test_roc_auc_std": float(np.std(aucs, ddof=1)) if len(aucs) > 1 else None,
            "frozen_val_tpr90_test_far_mean": float(np.mean(far90)) if far90 else None,
            "frozen_val_tpr90_test_tpr_mean": float(np.mean(tpr90)) if tpr90 else None,
            "paired_diff_vs_clifford_mse_mean": float(np.mean(paired_diff)) if m != "CliffordLTC" else 0.0,
            "paired_diff_vs_clifford_ci_95": bootstrap_ci(paired_diff, seed=42) if m != "CliffordLTC" else [0.0, 0.0],
            "paired_ttest_t": paired_t,
            "paired_ttest_p": paired_p,
        }

    post_provenance = capture_code_provenance()
    endpoint_matched = compare_endpoint_provenance(pre_provenance, post_provenance)

    report = {
        "suite_name": "GNC-Bench Synthetic Sequence Benchmark v3 (Rehabilitated Protocol)",
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "git": pre_provenance["git"],
        "script_sha256": pre_provenance["script_sha256"],
        "dataset_loader_sha256": pre_provenance["dataset_loader_sha256"],
        "clifford_ltc_sha256": pre_provenance["clifford_ltc_sha256"],
        "pre_run_provenance": pre_provenance,
        "post_run_provenance": post_provenance,
        "endpoint_provenance_matched": endpoint_matched,
        "environment": {
            "platform": platform.platform(),
            "python_executable": sys.executable,
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "torch_version": torch.__version__,
            "device": str(device),
            "total_wall_seconds": total_wall,
            "max_rss_mb": round(max_rss_bytes / (1024.0 * 1024.0), 2),
        },
        "protocol": {
            "description": "Synthetic AR(1) low-pass noise tracking and injected event-window discrimination (class 1 transient pulse vs class 2 sustained step). Not ERA5/Dryden or physical turbine validation.",
            "seeds": seeds,
            "train_epochs": train_epochs,
            "sample_rate_hz": 200.0,
            "dt_sec": 0.005,
            "train_duration_sec": train_duration_sec,
            "val_duration_sec": val_duration_sec,
            "test_duration_sec": test_duration_sec,
            "threshold_selection": "Selected on validation split only, applied frozen to untouched test split.",
            "historical_v2_protected": str(HISTORICAL_V2_PATH),
        },
        "aggregated": aggregated,
        "per_seed": per_seed_results,
    }

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {_display_path(out_file)} (wall={total_wall}s, rss={report['environment']['max_rss_mb']} MB)")
    return report, out_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run rehabilitated GNC-Bench v3 synthetic benchmark.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43], help="Base seeds (disjoint train/val/test mapped automatically).")
    parser.add_argument("--epochs", type=int, default=5, help="Training epochs per model per seed.")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "mps", "cuda", "auto"], help="Execution device.")
    parser.add_argument("--train-duration", type=float, default=2.5, help="Train sequence duration in seconds.")
    parser.add_argument("--val-duration", type=float, default=2.5, help="Validation sequence duration in seconds.")
    parser.add_argument("--test-duration", type=float, default=5.0, help="Test sequence duration in seconds.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Dedicated run directory for results.json.")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing results.json in --output-dir.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_benchmark(
        seeds=args.seeds,
        train_epochs=args.epochs,
        device_name=args.device,
        output_dir=args.output_dir,
        overwrite=args.overwrite,
        train_duration_sec=args.train_duration,
        val_duration_sec=args.val_duration,
        test_duration_sec=args.test_duration,
    )
