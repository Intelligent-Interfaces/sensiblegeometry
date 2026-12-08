"""
Finite SO(3) rotation characterization harness for Paper 5 (P2).

Evaluates PyTorchCliffordLTCNode (CPU float32) under Cl(3,0) rotor sandwich
transformations M' = R M R~ without claiming global SO(3) equivariance.

Separates:
  1. Independent rotation-implementation controls (identity, rotor norm,
     90-degree axis rotations, inverse round-trip, Rodrigues matrix check).
  2. Question A — Fixed-parameter equivariance:
       F(R I R~, R x R~; w, b)  vs.  R F(I, x; w, b) R~
  3. Question B — Transformed-parameter covariance:
       F(R I R~, R x R~; R w R~, R b R~)  vs.  R F(I, x; w, b) R~

Usage (from repository root):
  python3 research/python/rotation_characterization.py \\
    --output research/results/paper5-architecture-validation/p2_rotation_results.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from research.python.clifford_ltc import PyTorchCliffordLTCNode, clifford_product

DEFAULT_RUNS_DIR = REPO_ROOT / "research/results/paper5-architecture-validation/runs"
NEAR_ZERO_FLOOR = 1e-6
EQUIV_TOL_ATOL = 1e-5


# ── Cl(3,0) Rotor & Sandwich Product Utilities ───────────────────────────────
# Basis order: [1, e1, e2, e3, e12, e23, e31, e123], e31 = e3 * e1 = -e1 * e3.
# Active right-handed rotation by angle theta about unit axis u = (ux, uy, uz):
#   unit bivector plane B = ux*e23 + uy*e31 + uz*e12  (B^2 = -1)
#   rotor R = cos(theta/2) - B * sin(theta/2)
#   reverse R~ = cos(theta/2) + B * sin(theta/2)
#   sandwich: M' = R * M * R~

def reverse_mv(m: torch.Tensor) -> torch.Tensor:
    """Cl(3,0) reversion: signs (+1, +1, +1, +1, -1, -1, -1, -1)."""
    signs = torch.tensor([1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0], dtype=m.dtype, device=m.device)
    return m * signs


def make_rotor(axis: List[float], angle_rad: float, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    u = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(u))
    if norm == 0.0:
        raise ValueError("Rotation axis must be nonzero")
    u = u / norm
    half = 0.5 * float(angle_rad)
    c = float(np.cos(half))
    s = float(np.sin(half))
    # B = ux*e23 + uy*e31 + uz*e12 -> indices (e12=4, e23=5, e31=6)
    r = torch.zeros(8, dtype=dtype, device="cpu")
    r[0] = c
    r[4] = -u[2] * s
    r[5] = -u[0] * s
    r[6] = -u[1] * s
    return r


def rotate_mv(r: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """Apply sandwich product R * M * R~ supporting batched M (..., 8)."""
    r_b = r.expand_as(m)
    r_rev = reverse_mv(r).expand_as(m)
    return clifford_product(clifford_product(r_b, m), r_rev)


def rodrigues_matrix(axis: List[float], angle_rad: float) -> np.ndarray:
    u = np.asarray(axis, dtype=np.float64)
    u = u / np.linalg.norm(u)
    ux, uy, uz = u
    K = np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=np.float64)
    I = np.eye(3, dtype=np.float64)
    return I + np.sin(angle_rad) * K + (1.0 - np.cos(angle_rad)) * (K @ K)


# ── Helpers ──────────────────────────────────────────────────────────────────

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
            dirty = subprocess.check_output(
                [git_bin, "-C", str(REPO_ROOT), "status", "--porcelain"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            return {"commit": commit, "working_tree_clean": dirty == ""}
        except (OSError, subprocess.CalledProcessError):
            continue
    return {"commit": "unknown", "working_tree_clean": None}


def error_metrics(a: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    abs_err = np.abs(a64 - b64)
    rel_err = abs_err / np.maximum(np.abs(b64), NEAR_ZERO_FLOOR)
    return {
        "max_abs_error": float(np.max(abs_err)),
        "l2_error": float(np.linalg.norm(a64 - b64)),
        "max_scale_aware_rel_error": float(np.max(rel_err)),
        "per_component_abs_error": [float(x) for x in abs_err],
        "per_component_rel_error": [float(x) for x in rel_err],
    }


def summarize_distribution(values: List[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "min": float(np.min(arr)),
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
        "fraction_below_1e_5": float(np.mean(arr <= EQUIV_TOL_ATOL)),
    }


# ── Step 1: Independent Rotation Controls ────────────────────────────────────

def run_rotation_controls() -> Dict[str, Any]:
    controls: Dict[str, Any] = {}
    mixed = torch.tensor([0.7, 1.2, -0.8, 0.5, -0.4, 0.9, -0.6, 0.3], dtype=torch.float32)

    # 1. Identity rotation
    r_id = make_rotor([0.0, 0.0, 1.0], 0.0)
    id_err = float(torch.max(torch.abs(rotate_mv(r_id, mixed) - mixed)))
    controls["identity_rotation"] = {"max_abs_error": id_err, "passed": id_err < 1e-6}

    # 2. Rotor normalization R * R~ == 1
    r_arb = make_rotor([1.0, -2.0, 0.5], 1.2345)
    rr_rev = clifford_product(r_arb, reverse_mv(r_arb))
    one = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    norm_err = float(torch.max(torch.abs(rr_rev - one)))
    controls["rotor_normalization"] = {"max_abs_error": norm_err, "passed": norm_err < 1e-6}

    # 3. Known +90 deg axis rotations (vectors + bivectors + scalar/trivector)
    axis_checks = [
        ("rot_90_e3_e1_to_e2", [0.0, 0.0, 1.0], np.pi / 2, [0, 1, 0, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0, 0, 0]),
        ("rot_90_e3_e2_to_neg_e1", [0.0, 0.0, 1.0], np.pi / 2, [0, 0, 1, 0, 0, 0, 0, 0], [0, -1, 0, 0, 0, 0, 0, 0]),
        ("rot_90_e1_e2_to_e3", [1.0, 0.0, 0.0], np.pi / 2, [0, 0, 1, 0, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0, 0]),
        ("rot_90_e2_e3_to_e1", [0.0, 1.0, 0.0], np.pi / 2, [0, 0, 0, 1, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0, 0]),
        ("rot_90_e3_bivector_e23_to_e31", [0.0, 0.0, 1.0], np.pi / 2, [0, 0, 0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 0, 0, 1, 0]),
        ("rot_90_e3_scalar_and_trivector_inv", [0.0, 0.0, 1.0], np.pi / 2, [2.5, 0, 0, 0, 0, 0, 0, -1.5], [2.5, 0, 0, 0, 0, 0, 0, -1.5]),
    ]
    for name, axis, angle, inp, expected in axis_checks:
        r = make_rotor(axis, angle)
        got = rotate_mv(r, torch.tensor(inp, dtype=torch.float32))
        exp = torch.tensor(expected, dtype=torch.float32)
        err = float(torch.max(torch.abs(got - exp)))
        controls[name] = {"max_abs_error": err, "passed": err < 1e-6}

    # 4. Inverse round-trip R~ (R M R~) R == M
    rt = rotate_mv(reverse_mv(r_arb), rotate_mv(r_arb, mixed))
    rt_err = float(torch.max(torch.abs(rt - mixed)))
    controls["inverse_round_trip"] = {"max_abs_error": rt_err, "passed": rt_err < 1e-6}

    # 5. Rodrigues 3x3 cross-check on vector grade
    vec_in = np.array([1.2, -0.8, 0.5], dtype=np.float64)
    rod_out = rodrigues_matrix([1.0, -2.0, 0.5], 1.2345) @ vec_in
    mv_in = torch.tensor([0.0, vec_in[0], vec_in[1], vec_in[2], 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    mv_out = rotate_mv(r_arb, mv_in).numpy()[1:4]
    rod_err = float(np.max(np.abs(mv_out - rod_out)))
    controls["rodrigues_vector_crosscheck"] = {"max_abs_error": rod_err, "passed": rod_err < 1e-6}

    all_passed = all(v["passed"] for v in controls.values())
    return {"all_passed": all_passed, "checks": controls}


# ── Step 2: Single-Case Evaluation (Question A & Question B) ─────────────────

def evaluate_rotation_case(
    node: PyTorchCliffordLTCNode,
    inputs: torch.Tensor,
    state: torch.Tensor,
    axis: List[float],
    angle_rad: float,
    dt: float,
) -> Dict[str, Any]:
    """
    inputs: (1, input_size, 8), state: (1, 8)
    Returns separate metrics for:
      - fixed_parameter_equivariance: F(R I R~, R x R~; w, b) vs R F(I, x; w, b) R~
      - transformed_parameter_covariance: F(R I R~, R x R~; R w R~, R b R~) vs R F(I, x; w, b) R~
    """
    r = make_rotor(axis, angle_rad, dtype=inputs.dtype)
    with torch.no_grad():
        y_base = node(inputs, state, dt=dt)                       # (1, 8)
        y_rot_out = rotate_mv(r, y_base)                          # R F(I, x; w, b) R~

        inputs_rot = rotate_mv(r, inputs)                         # R I R~
        state_rot = rotate_mv(r, state)                           # R x R~

        # Question A: fixed parameters
        y_fixed = node(inputs_rot, state_rot, dt=dt)

        # Question B: transformed parameters
        node_cov = PyTorchCliffordLTCNode(input_size=node.input_size, tau_base=node.tau_base)
        node_cov.weights.copy_(rotate_mv(r, node.weights))
        node_cov.bias.copy_(rotate_mv(r, node.bias))
        y_cov = node_cov(inputs_rot, state_rot, dt=dt)

    y_rot_out_np = y_rot_out[0].numpy()
    y_fixed_np = y_fixed[0].numpy()
    y_cov_np = y_cov[0].numpy()

    return {
        "axis": [float(v) for v in axis],
        "angle_rad": float(angle_rad),
        "tau_base": float(node.tau_base),
        "dt": float(dt),
        "weights": node.weights.detach().cpu().numpy().tolist(),
        "bias": node.bias.detach().cpu().numpy().tolist(),
        "inputs": inputs[0].detach().cpu().numpy().tolist(),
        "state": state[0].detach().cpu().numpy().tolist(),
        "expected_rotated_output": [float(x) for x in y_rot_out_np],
        "fixed_parameter_equivariance": {
            "actual_output": [float(x) for x in y_fixed_np],
            **error_metrics(y_fixed_np, y_rot_out_np),
        },
        "transformed_parameter_covariance": {
            "actual_output": [float(x) for x in y_cov_np],
            **error_metrics(y_cov_np, y_rot_out_np),
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run P2 finite SO(3) rotation characterization.")
    parser.add_argument("--seed", type=int, default=20261206, help="Random seed for sampled rotations/states.")
    parser.add_argument("--num-samples", type=int, default=32, help="Number of sampled rotation trials.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON path (defaults to a timestamped path under runs/).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing output file (refused by default).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.output is not None:
        output_path = args.output.resolve()
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output_path = (DEFAULT_RUNS_DIR / f"p2_rotation_{stamp}.json").resolve()

    if output_path.exists() and not args.overwrite:
        print(
            f"ERROR: Refusing to overwrite existing evidence file: {output_path}\n"
            "Pass a distinct --output path or explicitly specify --overwrite.",
            file=sys.stderr,
        )
        return 2

    # 1. Validate rotation implementation first
    controls = run_rotation_controls()
    if not controls["all_passed"]:
        print("ERROR: Rotation implementation controls failed; aborting characterization.", file=sys.stderr)
        return 1

    # 2. Deterministic cases
    deterministic_cases: Dict[str, Any] = {}

    # 2a. Exact reproduction of preliminary counterexample in results.md:
    # default-initialized 1-input node, zero state, input e1, +90 deg about e3, dt=0.1
    node_default = PyTorchCliffordLTCNode(input_size=1, tau_base=1.0)
    inp_e1 = torch.tensor([[[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]], dtype=torch.float32)
    st_zero = torch.zeros((1, 8), dtype=torch.float32)
    deterministic_cases["repro_preliminary_90deg_e3_default_node"] = evaluate_rotation_case(
        node_default, inp_e1, st_zero, [0.0, 0.0, 1.0], np.pi / 2.0, dt=0.1
    )

    # 2b. Mixed-grade nonzero-state deterministic suite (2 input channels)
    node_det = PyTorchCliffordLTCNode(input_size=2, tau_base=1.0)
    with torch.no_grad():
        node_det.weights.copy_(
            torch.tensor(
                [
                    [0.35, -0.2, 0.15, 0.4, -0.1, 0.25, -0.3, 0.05],
                    [-0.15, 0.3, -0.25, 0.1, 0.2, -0.35, 0.15, -0.1],
                ],
                dtype=torch.float32,
            )
        )
        node_det.bias.copy_(torch.tensor([0.05, -0.02, 0.04, -0.01, 0.03, -0.05, 0.02, -0.03], dtype=torch.float32))
    inp_mixed = torch.tensor(
        [
            [
                [0.8, -0.5, 0.9, 0.3, -0.4, 0.2, -0.6, 0.1],
                [-0.7, 0.6, -0.2, 0.8, 0.3, -0.5, 0.4, -0.2],
            ]
        ],
        dtype=torch.float32,
    )
    st_mixed = torch.tensor([[0.6, -0.4, 0.5, -0.3, 0.7, -0.5, 0.4, -0.6]], dtype=torch.float32)

    for name, axis, angle in [
        ("identity_0deg_mixed_state", [0.0, 0.0, 1.0], 0.0),
        ("rot_90deg_e1_mixed_state", [1.0, 0.0, 0.0], np.pi / 2.0),
        ("rot_90deg_e2_mixed_state", [0.0, 1.0, 0.0], np.pi / 2.0),
        ("rot_90deg_e3_mixed_state", [0.0, 0.0, 1.0], np.pi / 2.0),
        ("rot_45deg_diag_axis_mixed_state", [1.0, 1.0, 1.0], np.pi / 4.0),
    ]:
        deterministic_cases[name] = evaluate_rotation_case(node_det, inp_mixed, st_mixed, axis, angle, dt=0.1)

    # 3. Reproducible finite sample (N trials, seeded NumPy RNG)
    rng = np.random.default_rng(args.seed)
    sampled_trials: List[Dict[str, Any]] = []
    for idx in range(args.num_samples):
        axis_vec = rng.normal(size=3)
        axis_vec = axis_vec / np.linalg.norm(axis_vec)
        angle = float(rng.uniform(0.0, 2.0 * np.pi))

        node_s = PyTorchCliffordLTCNode(input_size=2, tau_base=1.0)
        with torch.no_grad():
            node_s.weights.copy_(torch.tensor(rng.normal(0.0, 0.3, size=(2, 8)), dtype=torch.float32))
            node_s.bias.copy_(torch.tensor(rng.normal(0.0, 0.1, size=(8,)), dtype=torch.float32))
        inp_s = torch.tensor(rng.normal(0.0, 1.0, size=(1, 2, 8)), dtype=torch.float32)
        st_s = torch.tensor(rng.normal(0.0, 0.5, size=(1, 8)), dtype=torch.float32)

        res = evaluate_rotation_case(node_s, inp_s, st_s, axis_vec.tolist(), angle, dt=0.1)
        res["trial_index"] = idx
        sampled_trials.append(res)

    fixed_max_errs = [t["fixed_parameter_equivariance"]["max_abs_error"] for t in sampled_trials]
    cov_max_errs = [t["transformed_parameter_covariance"]["max_abs_error"] for t in sampled_trials]
    fixed_rel_errs = [t["fixed_parameter_equivariance"]["max_scale_aware_rel_error"] for t in sampled_trials]
    cov_rel_errs = [t["transformed_parameter_covariance"]["max_scale_aware_rel_error"] for t in sampled_trials]

    report = {
        "artifact": "paper5-p2-rotation-characterization",
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "git": git_info(),
        "harness_path": "research/python/rotation_characterization.py",
        "harness_sha256": sha256_file(Path(__file__).resolve()),
        "environment": {
            "platform": platform.platform(),
            "python_executable": sys.executable,
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "torch_version": torch.__version__,
            "device": "cpu",
            "dtype": "float32",
        },
        "conventions": {
            "basis_order": ["1", "e1", "e2", "e3", "e12", "e23", "e31", "e123"],
            "sign_convention": "e31 = e3 * e1 = -e1 * e3; e123 = e1 * e2 * e3",
            "rotation_direction": "active right-handed rotation by angle theta about unit axis u",
            "rotor_formula": "R = cos(theta/2) - (ux*e23 + uy*e31 + uz*e12)*sin(theta/2); M' = R * M * R~",
            "near_zero_relative_error_floor": NEAR_ZERO_FLOOR,
            "summary_tolerance_atol": EQUIV_TOL_ATOL,
            "sampling": {
                "seed": args.seed,
                "num_samples": args.num_samples,
                "axis_distribution": "uniform on S^2 via normalized N(0, I_3)",
                "angle_distribution": "Uniform(0, 2*pi)",
                "inputs_distribution": "N(0, 1) shape (1, 2, 8)",
                "state_distribution": "N(0, 0.5) shape (1, 8)",
                "weights_distribution": "N(0, 0.3) shape (2, 8); bias N(0, 0.1) shape (8,)",
                "tau": 1.0,
                "dt": 0.1,
            },
        },
        "rotation_controls": controls,
        "summary": {
            "controls_all_passed": controls["all_passed"],
            "repro_preliminary_90deg_e3_fixed_max_abs_error": deterministic_cases[
                "repro_preliminary_90deg_e3_default_node"
            ]["fixed_parameter_equivariance"]["max_abs_error"],
            "repro_preliminary_90deg_e3_cov_max_abs_error": deterministic_cases[
                "repro_preliminary_90deg_e3_default_node"
            ]["transformed_parameter_covariance"]["max_abs_error"],
            "identity_0deg_fixed_max_abs_error": deterministic_cases["identity_0deg_mixed_state"][
                "fixed_parameter_equivariance"
            ]["max_abs_error"],
            "sampled_fixed_parameter_max_abs_error": summarize_distribution(fixed_max_errs),
            "sampled_fixed_parameter_max_rel_error": summarize_distribution(fixed_rel_errs),
            "sampled_transformed_parameter_max_abs_error": summarize_distribution(cov_max_errs),
            "sampled_transformed_parameter_max_rel_error": summarize_distribution(cov_rel_errs),
        },
        "deterministic_cases": deterministic_cases,
        "sampled_trials": sampled_trials,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report["summary"], indent=2))
    print(f"Wrote {_display_path(output_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
