"""
Matched cross-runtime conformance harness for Paper 5 (P1).

Compares:
  1. Cl(3,0) geometric product across an independent first-principles Cayley-table
     reference (float64), Rust/WASM (engine/pkg/engine_bg.wasm, f64), TypeScript
     (JSMultivector, IEEE-754 float64), PyTorch (clifford_product, CPU float32),
     and generated JAX (clifford_product from JAXExporter.ts, CPU float32).
  2. Single-node Clifford LTC updates across the independent float64 reference,
     TypeScript (CliffordLTCNode), PyTorch (PyTorchCliffordLTCNode, CPU float32),
     and generated Flax/JAX (CliffordLTCNetwork, CPU float32).
  3. A negative-control mutation test confirming the harness detects deliberate
     discrepancies.

Usage (from repository root):
  /Library/Frameworks/Python.framework/Versions/3.11/bin/python3 research/python/cross_runtime_conformance.py
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

# Force CPU execution before importing JAX/Flax and PyTorch
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
jax.config.update("jax_platform_name", "cpu")
import jax.numpy as jnp
import flax
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from research.python.clifford_ltc import PyTorchCliffordLTCNode, clifford_product as torch_clifford_product

FIXTURE_PATH = REPO_ROOT / "research/results/paper5-architecture-validation/p1_cross_runtime_fixture.json"
OUTPUT_PATH = REPO_ROOT / "research/results/paper5-architecture-validation/p1_cross_runtime_results.json"
WASM_PATH = REPO_ROOT / "engine/pkg/engine_bg.wasm"
WASM_JS_PATH = REPO_ROOT / "engine/pkg/engine.js"


# ── Independent First-Principles Cl(3,0) Reference ───────────────────────────

CANONICAL_BLADES: List[Tuple[int, ...]] = [
    (),          # 0: 1
    (1,),        # 1: e1
    (2,),        # 2: e2
    (3,),        # 3: e3
    (1, 2),      # 4: e12
    (2, 3),      # 5: e23
    (3, 1),      # 6: e31 = e3 * e1
    (1, 2, 3),   # 7: e123
]


def _reduce_generator_word(word: Tuple[int, ...]) -> Tuple[int, int]:
    """
    Reduce a product of generators from {1, 2, 3} under e_i e_j = -e_j e_i (i != j),
    e_i^2 = +1, returning (sign, canonical_blade_index).
    """
    sign = 1
    seq = list(word)
    # Bubble-sort into ascending order, tracking swaps and cancelling adjacent pairs
    changed = True
    while changed:
        changed = False
        i = 0
        while i < len(seq) - 1:
            if seq[i] == seq[i + 1]:
                del seq[i : i + 2]
                changed = True
            elif seq[i] > seq[i + 1]:
                seq[i], seq[i + 1] = seq[i + 1], seq[i]
                sign = -sign
                changed = True
            else:
                i += 1
    t = tuple(seq)
    if t == (1, 3):
        # Canonical blade 6 is e31 = e3 * e1 = -e1 * e3
        return -sign, 6
    return sign, CANONICAL_BLADES.index(t)


def build_independent_cayley_table() -> Tuple[np.ndarray, np.ndarray]:
    """Return (idx_table[8,8], sign_table[8,8]) derived purely from generator rules."""
    idx_table = np.zeros((8, 8), dtype=np.int64)
    sign_table = np.zeros((8, 8), dtype=np.float64)
    for i, bi in enumerate(CANONICAL_BLADES):
        for j, bj in enumerate(CANONICAL_BLADES):
            s, k = _reduce_generator_word(bi + bj)
            idx_table[i, j] = k
            sign_table[i, j] = float(s)
    return idx_table, sign_table


CAYLEY_IDX, CAYLEY_SIGN = build_independent_cayley_table()


def ref_geometric_product(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    out = np.zeros(8, dtype=np.float64)
    for i in range(8):
        for j in range(8):
            out[CAYLEY_IDX[i, j]] += CAYLEY_SIGN[i, j] * a64[i] * b64[j]
    return out


def ref_ltc_step(
    inputs: np.ndarray,
    state: np.ndarray,
    weights: np.ndarray,
    bias: np.ndarray,
    tau: float,
    dt: float,
    use_liquid_tau: bool = True,
) -> np.ndarray:
    coupling = np.asarray(bias, dtype=np.float64).copy()
    for i in range(weights.shape[0]):
        coupling += ref_geometric_product(weights[i], inputs[i])
    coupling += 0.5 * np.asarray(state, dtype=np.float64)
    f_val = 1.0 / (1.0 + np.exp(-coupling)) - 0.5
    if use_liquid_tau:
        f_norm = float(np.sum(np.abs(f_val[:4])))
        eff_tau = 1.0 / (1.0 / float(tau) + f_norm)
    else:
        eff_tau = float(tau)
    decay = -np.asarray(state, dtype=np.float64) / eff_tau
    return np.asarray(state, dtype=np.float64) + float(dt) * (decay + f_val)


# ── Node Subprocess Adapters (Rust/WASM, TypeScript, JAX Exporter) ───────────

def run_node_bridge(fixture: Dict[str, Any]) -> Dict[str, Any]:
    """
    Execute Rust/WASM algebra, TypeScript algebra + LTC, and JAXExporter code
    generation directly against repository files via Node.
    """
    node_script = r"""
import { readFileSync } from 'node:fs';
import init, { initSync, Multivector } from './engine/pkg/engine.js';
import { JSMultivector, CliffordLTCNode } from './frontend/src/lib/physics/CliffordLiquidNetwork.ts';
import { generateJAX } from './frontend/src/lib/physics/JAXExporter.ts';

const fixture = JSON.parse(readFileSync(0, 'utf-8'));

// Initialize freshly built Rust/WASM engine synchronously from engine_bg.wasm
const wasmBytes = readFileSync('./engine/pkg/engine_bg.wasm');
initSync({ module: wasmBytes });

function toArrWasm(m) {
  return [
    m.get_scalar(), m.get_vector_x(), m.get_vector_y(), m.get_vector_z(),
    m.get_bivector_xy(), m.get_bivector_yz(), m.get_bivector_zx(), m.get_trivector()
  ];
}

function toArrJs(m) {
  return [m.s, m.x, m.y, m.z, m.xy, m.yz, m.zx, m.t];
}

// 1. All 64 basis-blade products
const rustBasis = [];
const tsBasis = [];
for (let i = 0; i < 8; i++) {
  for (let j = 0; j < 8; j++) {
    const a = Array(8).fill(0); a[i] = 1.0;
    const b = Array(8).fill(0); b[j] = 1.0;
    const ma = new Multivector(...a);
    const mb = new Multivector(...b);
    const mres = ma.geometric_product(mb);
    rustBasis.push(toArrWasm(mres));
    ma.free(); mb.free(); mres.free();

    const ja = new JSMultivector(...a);
    const jb = new JSMultivector(...b);
    tsBasis.push(toArrJs(ja.geometric_product(jb)));
  }
}

// 2. Mixed-grade algebra cases
const rustMixed = {};
const tsMixed = {};
for (const c of fixture.algebra_mixed_grade_cases) {
  const ma = new Multivector(...c.a);
  const mb = new Multivector(...c.b);
  const mres = ma.geometric_product(mb);
  rustMixed[c.name] = toArrWasm(mres);
  ma.free(); mb.free(); mres.free();

  const ja = new JSMultivector(...c.a);
  const jb = new JSMultivector(...c.b);
  tsMixed[c.name] = toArrJs(ja.geometric_product(jb));
}

// 3. Matched single-node TypeScript LTC cases
const tsLtc = {};
for (const c of fixture.ltc_cases) {
  const node = new CliffordLTCNode(c.inputs_per_node);
  node.tau = c.tau;
  node.weights = c.weights.map(w => new JSMultivector(...w));
  node.bias = new JSMultivector(...c.bias);
  node.restoreState(c.initial_state);
  const traj = [];
  for (const stepInputs of c.steps) {
    const inMvs = stepInputs.map(v => new JSMultivector(...v));
    const out = node.forward(inMvs, c.dt);
    traj.push(toArrJs(out));
  }
  tsLtc[c.name] = traj;
}

// 4. Generate Flax/JAX code for each LTC case's tau (2-node input -> 1-node LTC)
const allGrades = { scalar: true, vector: true, bivector: true, trivector: true };
const jaxCodes = {};
for (const c of fixture.ltc_cases) {
  jaxCodes[c.name] = generateJAX([
    {
      type: 'input',
      nodes: c.inputs_per_node,
      grades: allGrades,
      tau: 1.0,
      activation: 'identity',
      initialization: 'glorot_uniform',
      normalization: false,
      dropout: 0
    },
    {
      type: 'ltc_recurrent',
      nodes: 1,
      grades: allGrades,
      tau: c.tau,
      activation: 'geometric_sigmoid',
      initialization: 'glorot_uniform',
      normalization: false,
      dropout: 0
    }
  ]);
}

process.stdout.write(JSON.stringify({ rustBasis, tsBasis, rustMixed, tsMixed, tsLtc, jaxCodes }));
"""
    proc = subprocess.run(
        ["node", "--experimental-transform-types", "--input-type=module", "-e", node_script],
        cwd=str(REPO_ROOT),
        input=json.dumps(fixture),
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Node bridge failed (rc={proc.returncode}):\n{proc.stderr}")
    return json.loads(proc.stdout)


# ── Error Metric Helpers ─────────────────────────────────────────────────────

def compare_arrays(actual: np.ndarray, ref: np.ndarray, atol: float, rtol: float) -> Dict[str, Any]:
    a = np.asarray(actual, dtype=np.float64)
    b = np.asarray(ref, dtype=np.float64)
    abs_err = np.abs(a - b)
    tol = atol + rtol * np.abs(b)
    passed = bool(np.all(abs_err <= tol))
    denom = np.maximum(np.abs(b), 1e-12)
    rel_err = abs_err / denom
    return {
        "passed": passed,
        "max_abs_residual": float(np.max(abs_err)),
        "max_rel_residual": float(np.max(rel_err)),
        "per_component_abs_residual": [float(x) for x in abs_err.reshape(-1)] if abs_err.ndim == 1 else None,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    return subprocess.check_output(
        ["/Library/Developer/CommandLineTools/usr/bin/git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
        text=True,
    ).strip()


# ── Main Conformance Execution ───────────────────────────────────────────────

def main() -> int:
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    atol = float(fixture["tolerance"]["atol"])
    rtol = float(fixture["tolerance"]["rtol"])

    node_data = run_node_bridge(fixture)

    # Load generated JAX module (use first case for shared clifford_product)
    sample_jax_code = next(iter(node_data["jaxCodes"].values()))
    jax_ns_shared: Dict[str, Any] = {}
    exec(sample_jax_code, jax_ns_shared)
    jax_clifford_product = jax_ns_shared["clifford_product"]

    # ── 1. Algebra checks: 64 basis pairs + 4 mixed-grade cases ──────────────
    basis_ref = []
    torch_basis = []
    jax_basis = []
    for i in range(8):
        for j in range(8):
            a = np.zeros(8, dtype=np.float64); a[i] = 1.0
            b = np.zeros(8, dtype=np.float64); b[j] = 1.0
            basis_ref.append(ref_geometric_product(a, b))
            t_res = torch_clifford_product(
                torch.tensor(a, dtype=torch.float32, device="cpu"),
                torch.tensor(b, dtype=torch.float32, device="cpu"),
            ).numpy()
            torch_basis.append(t_res.tolist())
            j_res = np.asarray(
                jax_clifford_product(jnp.asarray(a, dtype=jnp.float32), jnp.asarray(b, dtype=jnp.float32))
            )
            jax_basis.append(j_res.tolist())

    basis_ref_arr = np.asarray(basis_ref, dtype=np.float64)
    algebra_basis_summary = {}
    for name, vals in [
        ("rust_wasm_f64", node_data["rustBasis"]),
        ("typescript_f64", node_data["tsBasis"]),
        ("pytorch_cpu_f32", torch_basis),
        ("generated_jax_cpu_f32", jax_basis),
    ]:
        arr = np.asarray(vals, dtype=np.float64)
        res = compare_arrays(arr, basis_ref_arr, atol, rtol)
        # Explicit e31 sign checks: (e3*e1) is pair (3,1) -> index 3*8+1=25; (e1*e3) is pair (1,3) -> index 1*8+3=11
        res["e3_times_e1"] = [float(x) for x in arr[25]]
        res["e1_times_e3"] = [float(x) for x in arr[11]]
        algebra_basis_summary[name] = res

    algebra_mixed_results: Dict[str, Any] = {}
    for c in fixture["algebra_mixed_grade_cases"]:
        cname = c["name"]
        a = np.asarray(c["a"], dtype=np.float64)
        b = np.asarray(c["b"], dtype=np.float64)
        ref_out = ref_geometric_product(a, b)
        t_out = torch_clifford_product(
            torch.tensor(a, dtype=torch.float32, device="cpu"),
            torch.tensor(b, dtype=torch.float32, device="cpu"),
        ).numpy()
        j_out = np.asarray(
            jax_clifford_product(jnp.asarray(a, dtype=jnp.float32), jnp.asarray(b, dtype=jnp.float32))
        )
        algebra_mixed_results[cname] = {
            "reference_f64": [float(x) for x in ref_out],
            "rust_wasm_f64": {
                "output": [float(x) for x in node_data["rustMixed"][cname]],
                **compare_arrays(np.asarray(node_data["rustMixed"][cname]), ref_out, atol, rtol),
            },
            "typescript_f64": {
                "output": [float(x) for x in node_data["tsMixed"][cname]],
                **compare_arrays(np.asarray(node_data["tsMixed"][cname]), ref_out, atol, rtol),
            },
            "pytorch_cpu_f32": {
                "output": [float(x) for x in t_out],
                **compare_arrays(t_out, ref_out, atol, rtol),
            },
            "generated_jax_cpu_f32": {
                "output": [float(x) for x in j_out],
                **compare_arrays(j_out, ref_out, atol, rtol),
            },
        }

    # ── 2. Matched Single-Node Clifford LTC Checks ───────────────────────────
    ltc_results: Dict[str, Any] = {}
    for c in fixture["ltc_cases"]:
        cname = c["name"]
        weights = np.asarray(c["weights"], dtype=np.float64)  # (2, 8)
        bias = np.asarray(c["bias"], dtype=np.float64)        # (8,)
        init_state = np.asarray(c["initial_state"], dtype=np.float64)  # (8,)
        tau = float(c["tau"])
        dt = float(c["dt"])
        steps = [np.asarray(s, dtype=np.float64) for s in c["steps"]]

        # Independent float64 reference rollout (+ fixed-tau reference for liquid-vs-fixed check)
        ref_traj = []
        fixed_tau_traj = []
        st_ref = init_state.copy()
        st_fixed = init_state.copy()
        for step_in in steps:
            st_ref = ref_ltc_step(step_in, st_ref, weights, bias, tau, dt, use_liquid_tau=True)
            st_fixed = ref_ltc_step(step_in, st_fixed, weights, bias, tau, dt, use_liquid_tau=False)
            ref_traj.append(st_ref.copy())
            fixed_tau_traj.append(st_fixed.copy())

        # PyTorch rollout (CPU float32)
        pt_node = PyTorchCliffordLTCNode(input_size=c["inputs_per_node"], tau_base=tau)
        with torch.no_grad():
            pt_node.weights.copy_(torch.tensor(weights, dtype=torch.float32, device="cpu"))
            pt_node.bias.copy_(torch.tensor(bias, dtype=torch.float32, device="cpu"))
        pt_state = torch.tensor(init_state[None, :], dtype=torch.float32, device="cpu")
        pt_traj = []
        with torch.no_grad():
            for step_in in steps:
                pt_in = torch.tensor(step_in[None, :, :], dtype=torch.float32, device="cpu")
                pt_state = pt_node(pt_in, pt_state, dt=dt)
                pt_traj.append(pt_state[0].numpy().copy())

        # Generated Flax/JAX rollout (CPU float32)
        jax_code = node_data["jaxCodes"][cname]
        assert "geometric_layer_norm(h)" not in jax_code
        assert "nn.Dropout(" not in jax_code
        assert "mask_1 = jnp.array([1, 1, 1, 1, 1, 1, 1, 1], dtype=h.dtype)" in jax_code

        jax_ns: Dict[str, Any] = {}
        exec(jax_code, jax_ns)
        jax_model = jax_ns["CliffordLTCNetwork"]()
        assert abs(float(jax_model.ltc_tau1) - tau) < 1e-12
        dummy_x = jnp.zeros((1, c["inputs_per_node"], 8), dtype=jnp.float32)
        jax_params = jax_model.init(jax.random.PRNGKey(0), dummy_x)
        # Inject exact weights (in_n, out_n=1, 8) and bias (1, out_n=1, 8)
        jax_params = {
            "params": {
                "ltc_w1": jnp.asarray(weights[:, None, :], dtype=jnp.float32),
                "ltc_b1": jnp.asarray(bias[None, None, :], dtype=jnp.float32),
            }
        }
        jax_hidden = (jnp.asarray(init_state[None, None, :], dtype=jnp.float32),)
        jax_traj = []
        for step_in in steps:
            jax_x = jnp.asarray(step_in[None, :, :], dtype=jnp.float32)
            _y, jax_hidden = jax_model.apply(jax_params, jax_x, jax_hidden, dt=dt, deterministic=True)
            jax_traj.append(np.asarray(jax_hidden[0][0, 0], dtype=np.float64))

        ts_traj = [np.asarray(v, dtype=np.float64) for v in node_data["tsLtc"][cname]]

        final_ref = ref_traj[-1]
        liquid_vs_fixed_max_diff = float(np.max(np.abs(final_ref - fixed_tau_traj[-1])))

        ltc_results[cname] = {
            "num_steps": len(steps),
            "tau": tau,
            "dt": dt,
            "liquid_vs_fixed_tau_max_abs_diff": liquid_vs_fixed_max_diff,
            "final_reference_f64": [float(x) for x in final_ref],
            "typescript_f64": {
                "final_output": [float(x) for x in ts_traj[-1]],
                "all_steps": [[float(x) for x in s] for s in ts_traj],
                **compare_arrays(np.asarray(ts_traj), np.asarray(ref_traj), atol, rtol),
                "final_step_residuals": compare_arrays(ts_traj[-1], final_ref, atol, rtol),
            },
            "pytorch_cpu_f32": {
                "final_output": [float(x) for x in pt_traj[-1]],
                "all_steps": [[float(x) for x in s] for s in pt_traj],
                **compare_arrays(np.asarray(pt_traj), np.asarray(ref_traj), atol, rtol),
                "final_step_residuals": compare_arrays(pt_traj[-1], final_ref, atol, rtol),
            },
            "generated_jax_cpu_f32": {
                "final_output": [float(x) for x in jax_traj[-1]],
                "all_steps": [[float(x) for x in s] for s in jax_traj],
                **compare_arrays(np.asarray(jax_traj), np.asarray(ref_traj), atol, rtol),
                "final_step_residuals": compare_arrays(jax_traj[-1], final_ref, atol, rtol),
            },
        }

    # ── 3. Harness Negative Control (Mutation Test) ──────────────────────────
    ctrl_case = fixture["ltc_cases"][2]  # nonzero_state_liquid_vs_fixed_tau
    mut_weights = np.asarray(ctrl_case["weights"], dtype=np.float64).copy()
    mut_weights[0, 1] += 1e-2  # deliberate perturbation
    ref_clean = np.asarray(ltc_results[ctrl_case["name"]]["final_reference_f64"])
    mut_out = ref_ltc_step(
        np.asarray(ctrl_case["steps"][0], dtype=np.float64),
        np.asarray(ctrl_case["initial_state"], dtype=np.float64),
        mut_weights,
        np.asarray(ctrl_case["bias"], dtype=np.float64),
        float(ctrl_case["tau"]),
        float(ctrl_case["dt"]),
        use_liquid_tau=True,
    )
    mut_check = compare_arrays(mut_out, ref_clean, atol, rtol)
    negative_control = {
        "case": ctrl_case["name"],
        "mutation": "weights[0][1] += 1e-2",
        "detected_discrepancy": not mut_check["passed"],
        "max_abs_residual": mut_check["max_abs_residual"],
    }

    # Aggregate overall pass
    all_algebra_pass = all(v["passed"] for v in algebra_basis_summary.values()) and all(
        all(algebra_mixed_results[c][rt]["passed"] for rt in ["rust_wasm_f64", "typescript_f64", "pytorch_cpu_f32", "generated_jax_cpu_f32"])
        for c in algebra_mixed_results
    )
    all_ltc_pass = all(
        all(ltc_results[c][rt]["passed"] for rt in ["typescript_f64", "pytorch_cpu_f32", "generated_jax_cpu_f32"])
        for c in ltc_results
    )
    overall_pass = bool(all_algebra_pass and all_ltc_pass and negative_control["detected_discrepancy"])

    report = {
        "artifact": "paper5-p1-cross-runtime-conformance",
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "fixture_path": str(FIXTURE_PATH.relative_to(REPO_ROOT)),
        "wasm_provenance": {
            "wasm_path": str(WASM_PATH.relative_to(REPO_ROOT)),
            "engine_bg_wasm_sha256": sha256_file(WASM_PATH),
            "engine_js_sha256": sha256_file(WASM_JS_PATH),
        },
        "environment": {
            "platform": platform.platform(),
            "python_executable": sys.executable,
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "torch_version": torch.__version__,
            "torch_device": "cpu",
            "jax_version": jax.__version__,
            "jax_platform": jax.default_backend(),
            "flax_version": flax.__version__,
        },
        "tolerance": fixture["tolerance"],
        "summary": {
            "overall_passed": overall_pass,
            "algebra_64_basis_and_mixed_passed": all_algebra_pass,
            "ltc_matched_subset_passed": all_ltc_pass,
            "negative_control_detected_mutation": negative_control["detected_discrepancy"],
            "max_abs_residual_algebra": {
                rt: max(
                    algebra_basis_summary[rt]["max_abs_residual"],
                    *(algebra_mixed_results[c][rt]["max_abs_residual"] for c in algebra_mixed_results),
                )
                for rt in ["rust_wasm_f64", "typescript_f64", "pytorch_cpu_f32", "generated_jax_cpu_f32"]
            },
            "max_abs_residual_ltc": {
                rt: max(ltc_results[c][rt]["max_abs_residual"] for c in ltc_results)
                for rt in ["typescript_f64", "pytorch_cpu_f32", "generated_jax_cpu_f32"]
            },
        },
        "algebra_64_basis_products": algebra_basis_summary,
        "algebra_mixed_grade_cases": algebra_mixed_results,
        "ltc_matched_cases": ltc_results,
        "negative_control": negative_control,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report["summary"], indent=2))
    print(f"Wrote {OUTPUT_PATH.relative_to(REPO_ROOT)}")
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
