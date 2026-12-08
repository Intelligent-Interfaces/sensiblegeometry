"""
Section 2: Matched Revision Comparison (Pre-liquid_tau vs. Post-liquid_tau)
===========================================================================
Compares the exact historical `PyTorchCliffordLiquidNetwork` loaded from Git
commit `27f898f` (pre-liquid_tau, fixed tau_base decay) against the current
`HEAD` implementation (post-liquid_tau) under an identical shared protocol:
  - Same synthetic sequences, disjoint train and test splits, and matched
    2.5s durations (no validation split is generated because no threshold or
    hyperparameter selection is performed).
  - Same architecture (num_nodes=7, inputs_per_node=1, node-0 readout: 16
    active / 112 registered parameters), identical torch/numpy seeds, CPU
    float32, Adam lr=0.01, and chunked BPTT.
  - Primary metric: open-loop target-prediction MSE on shared held-out test
    sequences (synthetic diagnostic; not closed-loop tracking performance or
    evidence of physical/overall application improvement).
  - Built-in Section 2 gate: paired smoke test verifying shared fixtures,
    distinct pre/post forward dynamics, and end-to-end evaluation + paired
    analysis detection of a deliberate parameter perturbation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
import types
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy
from scipy import stats
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_DIR = Path(__file__).resolve().parent
for p in (str(REPO_ROOT), str(PYTHON_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmark_suite import (
    assert_disjoint_splits,
    bootstrap_ci,
    compare_endpoint_provenance,
    evaluate_model_on_sequence,
    generate_synthetic_dataset,
    git_info,
    sha256_file,
    split_seeds,
    train_clifford,
)

HISTORICAL_COMMIT = "27f898f"
DEFAULT_OUT_DIR = REPO_ROOT / "research/results/paper5-architecture-validation/gnc_bench_expansion"
PROTECTED_HISTORICAL_PATHS = {
    (REPO_ROOT / "research/results/gnc_bench_results.json").resolve(),
}


def _git_bin() -> str:
    which_git = shutil.which("git")
    if which_git:
        try:
            subprocess.check_output([which_git, "--version"], stderr=subprocess.DEVNULL)
            return which_git
        except (OSError, subprocess.CalledProcessError):
            pass
    if platform.system() == "Darwin":
        xcode_git = "/Library/Developer/CommandLineTools/usr/bin/git"
        if Path(xcode_git).exists():
            return xcode_git
    raise RuntimeError("No working git executable found")


def load_clifford_ltc_from_commit(commit: str) -> Tuple[types.ModuleType, str]:
    """Load research/python/clifford_ltc.py directly from a Git commit into an isolated module."""
    git = _git_bin()
    src = subprocess.check_output(
        [git, "-C", str(REPO_ROOT), "show", f"{commit}:research/python/clifford_ltc.py"],
        text=True,
    )
    src_sha = hashlib.sha256(src.encode("utf-8")).hexdigest()
    mod = types.ModuleType(f"clifford_ltc_{commit}")
    exec(compile(src, f"{commit}:research/python/clifford_ltc.py", "exec"), mod.__dict__)
    return mod, src_sha


def summarize_paired_results(pre_arr: np.ndarray, post_arr: np.ndarray) -> Dict[str, Any]:
    """Summarize paired pre/post MSE arrays; mark uncertainty unavailable when n < 2."""
    n = int(len(pre_arr))
    diff_arr = post_arr - pre_arr
    if n < 2:
        return {
            "num_seeds": n,
            "pre_liquid_tau_mse_mean": float(np.mean(pre_arr)),
            "pre_liquid_tau_mse_std": None,
            "post_liquid_tau_mse_mean": float(np.mean(post_arr)),
            "post_liquid_tau_mse_std": None,
            "paired_diff_post_minus_pre_mean": float(np.mean(diff_arr)),
            "paired_diff_post_minus_pre_ci_95": None,
            "paired_ttest_t": None,
            "paired_ttest_p": None,
            "uncertainty_note": "Unavailable for n < 2 seeds",
        }

    t_stat, p_val = stats.ttest_rel(post_arr, pre_arr)
    return {
        "num_seeds": n,
        "pre_liquid_tau_mse_mean": float(np.mean(pre_arr)),
        "pre_liquid_tau_mse_std": float(np.std(pre_arr, ddof=1)),
        "post_liquid_tau_mse_mean": float(np.mean(post_arr)),
        "post_liquid_tau_mse_std": float(np.std(post_arr, ddof=1)),
        "paired_diff_post_minus_pre_mean": float(np.mean(diff_arr)),
        "paired_diff_post_minus_pre_ci_95": bootstrap_ci(diff_arr, seed=42),
        "paired_ttest_t": None if math.isnan(float(t_stat)) else float(t_stat),
        "paired_ttest_p": None if math.isnan(float(p_val)) else float(p_val),
    }


def run_paired_smoke_test(pre_mod: types.ModuleType, post_mod: types.ModuleType) -> Dict[str, Any]:
    """
    Section 2 Gate:
      1. Confirm both revisions consume identical fixtures.
      2. Confirm nonzero-state forward pass exercises the changed liquid_tau decay.
      3. Confirm a deliberate parameter perturbation is detected both in the
         forward pass and end-to-end through evaluate_model_on_sequence and
         summarize_paired_results.
    """
    device = torch.device("cpu")
    torch.manual_seed(1234)
    pre_net = pre_mod.PyTorchCliffordLiquidNetwork(num_nodes=1, inputs_per_node=1).to(device)
    torch.manual_seed(1234)
    post_net = post_mod.PyTorchCliffordLiquidNetwork(num_nodes=1, inputs_per_node=1).to(device)

    inp = torch.tensor([[[[1.5, -1.0, 0.8, 0.5, -0.3, 0.4, -0.2, 0.1]]]], dtype=torch.float32)
    state = torch.tensor([[[1.2, -0.9, 0.7, -0.6, 0.5, -0.4, 0.3, -0.2]]], dtype=torch.float32)

    with torch.no_grad():
        out_pre = pre_net(inp, state, dt=0.2)
        out_post = post_net(inp, state, dt=0.2)
        dynamics_diff = float(torch.max(torch.abs(out_post - out_pre)).item())

        post_mut = post_mod.PyTorchCliffordLiquidNetwork(num_nodes=1, inputs_per_node=1).to(device)
        post_mut.load_state_dict(post_net.state_dict())
        post_mut.nodes[0].weights[0, 1] += 1e-2
        out_post_mut = post_mut(inp, state, dt=0.2)
        mutation_diff = float(torch.max(torch.abs(out_post_mut - out_post)).item())

    # End-to-end evaluation + paired analysis check on shared short synthetic sequences
    data_s0, mv_s0, tgt_s0 = generate_synthetic_dataset(90001, duration_sec=0.2)
    data_s1, mv_s1, tgt_s1 = generate_synthetic_dataset(90002, duration_sec=0.2)

    torch.manual_seed(1234)
    e2e_pre = pre_mod.PyTorchCliffordLiquidNetwork(num_nodes=7, inputs_per_node=1).to(device)
    torch.manual_seed(1234)
    e2e_post = post_mod.PyTorchCliffordLiquidNetwork(num_nodes=7, inputs_per_node=1).to(device)
    e2e_mut = post_mod.PyTorchCliffordLiquidNetwork(num_nodes=7, inputs_per_node=1).to(device)
    e2e_mut.load_state_dict(e2e_post.state_dict())
    with torch.no_grad():
        e2e_mut.nodes[0].weights[0, 1] += 1e-2

    pre_mses = np.array([
        float(np.mean(evaluate_model_on_sequence("CliffordLTC", e2e_pre, data_s0, mv_s0, tgt_s0, device=device)["errors"])),
        float(np.mean(evaluate_model_on_sequence("CliffordLTC", e2e_pre, data_s1, mv_s1, tgt_s1, device=device)["errors"])),
    ], dtype=np.float64)
    post_mses = np.array([
        float(np.mean(evaluate_model_on_sequence("CliffordLTC", e2e_post, data_s0, mv_s0, tgt_s0, device=device)["errors"])),
        float(np.mean(evaluate_model_on_sequence("CliffordLTC", e2e_post, data_s1, mv_s1, tgt_s1, device=device)["errors"])),
    ], dtype=np.float64)
    mut_mses = np.array([
        float(np.mean(evaluate_model_on_sequence("CliffordLTC", e2e_mut, data_s0, mv_s0, tgt_s0, device=device)["errors"])),
        float(np.mean(evaluate_model_on_sequence("CliffordLTC", e2e_mut, data_s1, mv_s1, tgt_s1, device=device)["errors"])),
    ], dtype=np.float64)

    e2e_pre_vs_post = summarize_paired_results(pre_mses, post_mses)
    e2e_post_vs_mut = summarize_paired_results(post_mses, mut_mses)
    e2e_dynamics_mse_diff = abs(e2e_pre_vs_post["paired_diff_post_minus_pre_mean"])
    e2e_mutation_mse_diff = abs(e2e_post_vs_mut["paired_diff_post_minus_pre_mean"])

    passed = bool(
        dynamics_diff > 1e-3
        and mutation_diff > 1e-5
        and e2e_dynamics_mse_diff > 1e-5
        and e2e_mutation_mse_diff > 1e-6
    )
    return {
        "passed": passed,
        "forward_pre_vs_post_max_abs_diff": dynamics_diff,
        "forward_deliberate_mutation_max_abs_diff": mutation_diff,
        "e2e_eval_pre_vs_post_abs_mse_diff": e2e_dynamics_mse_diff,
        "e2e_eval_mutation_abs_mse_diff": e2e_mutation_mse_diff,
    }


def capture_provenance() -> Dict[str, Any]:
    return {
        "git": git_info(),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "benchmark_suite_sha256": sha256_file(PYTHON_DIR / "benchmark_suite.py"),
        "dataset_loader_sha256": sha256_file(PYTHON_DIR / "dataset_loaders.py"),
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
    parser = argparse.ArgumentParser(description="Run Section 2 matched pre/post liquid_tau revision comparison.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument(
        "--duration",
        type=float,
        default=2.5,
        help="Matched duration (s) for train and test splits (no validation split is generated).",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    assert_disjoint_splits(args.seeds)

    if args.output is not None:
        out_path = args.output.resolve()
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out_path = (DEFAULT_OUT_DIR / f"s2_revision_comparison_{stamp}.json").resolve()

    if out_path in PROTECTED_HISTORICAL_PATHS:
        print(f"ERROR: Unconditionally refusing to overwrite protected historical artifact: {out_path}", file=sys.stderr)
        return 2

    if out_path.exists() and not args.overwrite:
        print(f"ERROR: Refusing to overwrite existing file: {out_path}", file=sys.stderr)
        return 2

    pre_prov = capture_provenance()
    pre_mod, pre_sha = load_clifford_ltc_from_commit(HISTORICAL_COMMIT)
    import clifford_ltc as post_mod
    post_sha = sha256_file(PYTHON_DIR / "clifford_ltc.py")

    smoke = run_paired_smoke_test(pre_mod, post_mod)
    if not smoke["passed"]:
        print(f"ERROR: Paired smoke test failed: {smoke}", file=sys.stderr)
        return 1
    print(
        f"Paired smoke test PASSED (fwd_diff={smoke['forward_pre_vs_post_max_abs_diff']:.6f}, "
        f"fwd_mut={smoke['forward_deliberate_mutation_max_abs_diff']:.6f}, "
        f"e2e_diff={smoke['e2e_eval_pre_vs_post_abs_mse_diff']:.6f}, "
        f"e2e_mut={smoke['e2e_eval_mutation_abs_mse_diff']:.6f})"
    )

    device = torch.device("cpu")
    t0 = time.perf_counter()
    per_seed: List[Dict[str, Any]] = []

    for s in args.seeds:
        st = time.perf_counter()
        sp = split_seeds(s)
        used_split_seeds = {"train": sp["train"], "test": sp["test"]}
        _, mv_tr, tgt_tr = generate_synthetic_dataset(used_split_seeds["train"], duration_sec=args.duration)
        data_te, mv_te, tgt_te = generate_synthetic_dataset(used_split_seeds["test"], duration_sec=args.duration)

        # Pre-liquid_tau (27f898f)
        torch.manual_seed(60000 + s)
        np.random.seed(60000 + s)
        m_pre = pre_mod.PyTorchCliffordLiquidNetwork(num_nodes=7, inputs_per_node=1)
        train_clifford(m_pre, mv_tr, tgt_tr, device=device, epochs=args.epochs)
        ev_pre = evaluate_model_on_sequence("CliffordLTC", m_pre, data_te, mv_te, tgt_te, device=device)
        mse_pre = float(np.mean(ev_pre["errors"]))

        # Post-liquid_tau (HEAD)
        torch.manual_seed(60000 + s)
        np.random.seed(60000 + s)
        m_post = post_mod.PyTorchCliffordLiquidNetwork(num_nodes=7, inputs_per_node=1)
        train_clifford(m_post, mv_tr, tgt_tr, device=device, epochs=args.epochs)
        ev_post = evaluate_model_on_sequence("CliffordLTC", m_post, data_te, mv_te, tgt_te, device=device)
        mse_post = float(np.mean(ev_post["errors"]))

        diff = mse_post - mse_pre
        wall_s = round(time.perf_counter() - st, 3)
        print(f"  Seed {s}: pre={mse_pre:.5f}, post={mse_post:.5f}, diff(post-pre)={diff:+.5f} ({wall_s}s)")
        per_seed.append({
            "base_seed": s,
            "split_seeds": used_split_seeds,
            "pre_liquid_tau_test_mse": mse_pre,
            "post_liquid_tau_test_mse": mse_post,
            "paired_diff_post_minus_pre": diff,
            "wall_seconds": wall_s,
        })

    pre_arr = np.array([r["pre_liquid_tau_test_mse"] for r in per_seed], dtype=np.float64)
    post_arr = np.array([r["post_liquid_tau_test_mse"] for r in per_seed], dtype=np.float64)
    summary = summarize_paired_results(pre_arr, post_arr)

    post_prov = capture_provenance()
    report = {
        "artifact": "gnc-bench-expansion-s2-matched-revision-comparison",
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "pre_run_provenance": pre_prov,
        "post_run_provenance": post_prov,
        "endpoint_provenance_matched": compare_endpoint_provenance(pre_prov, post_prov),
        "compared_revisions": {
            "historical_pre_liquid_tau": {"commit": HISTORICAL_COMMIT, "clifford_ltc_sha256": pre_sha},
            "current_post_liquid_tau": {"commit": pre_prov["git"]["commit"], "clifford_ltc_sha256": post_sha},
        },
        "protocol": {
            "scope_note": "Synthetic open-loop diagnostic only; not evidence of physical or overall application improvement",
            "metric": "open-loop target-prediction MSE on shared held-out test sequences (not closed-loop tracking)",
            "architecture": "PyTorchCliffordLiquidNetwork(num_nodes=7, inputs_per_node=1), node-0 readout (16 active / 112 registered params)",
            "seeds": args.seeds,
            "epochs": args.epochs,
            "duration_sec_train_and_test": args.duration,
            "validation_split_used": False,
            "device": "cpu",
            "dtype": "float32",
            "total_wall_seconds": round(time.perf_counter() - t0, 3),
        },
        "paired_smoke_test": smoke,
        "summary": summary,
        "per_seed": per_seed,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
