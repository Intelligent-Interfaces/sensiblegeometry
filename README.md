# SensibleGeometry

<!-- rumdl-disable MD033 MD041 -->
<div align="center">
  <img alt="SensibleGeometry Frontend Walkthrough" src="assets/frontend-walkthrough.gif" />
</div>

<div align="center">
  <a href="https://github.com/Intelligent-Interfaces/sensiblegeometry"><img alt="Rust Engine" src="https://img.shields.io/badge/engine-Rust%20%2B%20Wasm-orange.svg"></a>
  <a href="https://github.com/Intelligent-Interfaces/sensiblegeometry"><img alt="Frontend" src="https://img.shields.io/badge/frontend-Svelte%205%20%2B%20Vite-ff3e00.svg"></a>
  <a href="https://github.com/Intelligent-Interfaces/sensiblegeometry"><img alt="Backend" src="https://img.shields.io/badge/backend-Go%20Gateway-00add8.svg"></a>
  <a href="https://github.com/Intelligent-Interfaces/sensiblegeometry"><img alt="Research ML" src="https://img.shields.io/badge/research-PyTorch%20Clifford%20LTC-ee4c2c.svg"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-MIT-green.svg"></a>
</div>
<!-- rumdl-enable MD033 MD041 -->

**SensibleGeometry** is an open-source research prototype for interactive spatial computing and geometric neural control. It combines a 3D Clifford Geometric Algebra $\mathcal{C}\ell(3,0)$ core (Rust/WebAssembly and TypeScript), a Svelte 5 + Three.js 3D workspace, a development Go WebSocket-to-gRPC gateway, and offline PyTorch Clifford Liquid Time-Constant (LTC) scripts.

The name emphasizes sensible design and decision-making; it was inspired in part by the [MIT Senseable City Lab](https://senseable.mit.edu/).

> **Scope & Maturity Note:** SensibleGeometry is an early-stage simulated prototype, not a deployed industrial digital twin or safety-certified controller. Simulated wind fields, procedural audio feedback, and browser training loops operate on synthetic inputs; behavioral VHDL export (`VHDLExporter.ts`) emits `real`-type entities awaiting fixed-point synthesis, and the Go `/ws` WebSocket endpoint is unauthenticated and intended for local development only.

---

## Interactive Studio Overview

<div align="center">
  <img alt="SensibleGeometry Studio Views" src="assets/studio-views.gif" />
</div>

### Multi-Domain 3D Demos

| Storm-Resilient Drone Swarm | 7-DOF KUKA Robotic Arm | GE Haliade-X 14MW Turbine + Live RPM Telemetry |
| :---: | :---: | :---: |
| ![Drone Swarm Demo](assets/drone-swarm-demo.gif) | ![Robot Arm Demo](assets/robot-arm-demo.gif) | ![Turbine and Benchmark Demo](assets/turbine-benchmark-demo.gif) |

SensibleGeometry organizes its browser workspace (`frontend/`) around a full-bleed Three.js canvas paired with four dock views:

- **3D Canvas**: Renders simulated models across candidate domains (wind turbines, quadrotor swarms, articulated robotic arms, and conceptual geometry scenes) driven by synthetic fields.
- **Model Builder**: Configures physical contexts, control strategy selection (`Naive PID`, `Standard MLP`, `Clifford-Liquid GNC`), and a visual layer pipeline.
- **Training HUD**: Runs an isolated, local finite-difference update loop (`CliffordLiquidNetwork.ts`) on two fixed example vectors for in-browser experimentation.
- **Benchmark View**: Displays live simulation metrics with domain-specific units (showing `N/A` when unavailable and clearing stale metrics on domain change), alongside clearly labeled illustrative static reference plots and tables.
- **Code Inspector & Procedural Audio**: Provides an editable JAX/VHDL/JSON code preview (`GNCCodeInspector.svelte`) and Web Audio API aerodynamic sonification (`AeroAudioSynth.ts`).

---

## Mathematical Representation

Physical states are represented in the 8-dimensional Clifford algebra $\mathcal{C}\ell(3,0)$:

```math
M = s + v_1 e_1 + v_2 e_2 + v_3 e_3 + b_{12} e_1 e_2 + b_{23} e_2 e_3 + b_{31} e_3 e_1 + p\, e_1 e_2 e_3
```

unifying scalars (grade 0), vectors (grade 1), oriented planes/bivectors (grade 2), and pseudoscalars/trivectors (grade 3). Rotations are computed via rotors $R = \cos(\theta/2) - \hat{B}\sin(\theta/2)$ and the sandwich product $v' = R v \tilde{R}$. In the Rust engine (`engine/src/lib.rs`), multivectors use a contiguous `[f64; 8]` array; in TypeScript (`JSMultivector`), they use eight named numeric fields (`s, x, y, z, xy, yz, zx, t`).

Both the TypeScript (`CliffordLTCNode.forward`) and PyTorch (`PyTorchCliffordLTCNode.forward`) LTC nodes advance state using an Euler-style update with an input-dependent liquid time constant $\tau_{\mathrm{liq}} = (\tau^{-1} + \|f\|)^{-1}$:

```math
\mathbf{x}_{k+1} = \mathbf{x}_k + \Delta t \left(-\frac{1}{\tau_{\mathrm{liq}}}\,\mathbf{x}_k + f_k\right), \quad f_k = \sigma\!\left(\mathbf{b} + \sum_i \mathbf{w}_i \mathbf{I}_i + 0.5\,\mathbf{x}_k\right) - 0.5
```

Conformance tests in both TypeScript (`vitest`) and Python (`research/python/clifford_ltc.py`) verify this update and cross-validate the PyTorch matrix product against an independent componentwise $\mathcal{C}\ell(3,0)$ reference.

---

## Quickstart

### 1. Build the Rust/WebAssembly Engine & Launch Frontend

Requires Rust (`wasm32-unknown-unknown` target), `wasm-pack`, Node.js, and Python 3.11+ (for the JAX/Flax runtime export tests executed by `npm test`):

```bash
git clone https://github.com/Intelligent-Interfaces/sensiblegeometry.git
cd sensiblegeometry

# Provision Python test dependencies for JAX/Flax export runtime tests
python3 -m venv .venv
source .venv/bin/activate
pip install -r frontend/requirements-test.txt

cd engine
cargo test
wasm-pack build --target web

cd ../frontend
npm ci
npm run check
npm test
npm run dev
```

*(The JAX runtime test suite automatically uses `$PYTHON`, the root `.venv/bin/python3` if present, or `python3` on `PATH`.)*

### 2. Rust Engine Example (`engine/src/lib.rs`)

```rust
use engine::Multivector;

let v = Multivector::vector(1.0, 2.0, 0.0);
let theta = std::f64::consts::PI / 2.0;
let rotor = Multivector::new((theta / 2.0).cos(), 0.0, 0.0, 0.0, -(theta / 2.0).sin(), 0.0, 0.0, 0.0);
let rotor_dag = Multivector::new((theta / 2.0).cos(), 0.0, 0.0, 0.0, (theta / 2.0).sin(), 0.0, 0.0, 0.0);
let v_rotated = rotor.geometric_product(&v).geometric_product(&rotor_dag);
```

### 3. Offline PyTorch Research Module (`research/python/clifford_ltc.py`)

From the **repository root** (run `cd ..` if continuing from `frontend/`), install Python dependencies in a virtual environment (`torch` and `numpy`):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch numpy
```

Example usage:

```python
import torch
from research.python.clifford_ltc import PyTorchCliffordLiquidNetwork

# Initialize a 4-node Clifford Cl(3,0) LTC layer with 2 multivector inputs per node
model = PyTorchCliffordLiquidNetwork(num_nodes=4, inputs_per_node=2)

# Tensor shapes: inputs [batch, num_nodes, inputs_per_node, 8], states [batch, num_nodes, 8]
inputs = torch.randn(1, 4, 2, 8)
states = torch.zeros(1, 4, 8)

next_states = model(inputs, states, dt=0.016)
print(f"Output multivector state shape: {next_states.shape}")
```

Run the Python cross-validation and `liquid_tau` conformance self-test:

```bash
python3 research/python/clifford_ltc.py
```

### 4. Development Backend Gateway (`backend/`)

From the **repository root**:

```bash
cd backend
go test -v ./...
go run .
```

> **Security Boundary:** `/ws` is a **development-only, unauthenticated** WebSocket endpoint. By default it only accepts `localhost`, `127.0.0.1`, or same-host origins (set `ALLOW_ALL_WS_ORIGINS=true` only in trusted local setups). Do not expose `/ws` publicly without adding authentication and TLS.

---

## Historical Offline Research Benchmarks (`research/results/gnc_bench_results.json`)

The archived `research/results/gnc_bench_results.json` artifact records a **historical** 10-seed `GNC-Bench v2` run (50 epochs/seed on synthetic turbulence trajectories) captured **prior** to the `liquid_tau` update in `clifford_ltc.py` and prior to the current `research/python/benchmark_suite.py` (`v3`, 100-epoch) configuration. It is shown here as historical reference only (separate from the browser UI's illustrative static tables) and must be regenerated before attributing results to the updated `liquid_tau` dynamics:

| Model | Params | Tracking MSE (mean ± std) | FAR @ 90% TPR |
|---|---:|---:|---:|
| **PID** | 14 | `2.046 ± 0.040` | `0.00%` |
| **MLP** | 1,443 | `0.916 ± 0.071` | `33.50%` |
| **NeuralODE** | 1,443 | `1.875 ± 0.820` | `0.33%` |
| **CliffordLTC** | **112** | **`1.510 ± 0.091`** | **`11.50%`** |

These offline results evaluate synthetic benchmark sequences only and do not establish physical turbine or UAV field performance.

---

## Repository Structure

```text
sensiblegeometry/
├── README.md                  # Project documentation
├── LICENSE                    # MIT License
├── assets/                    # Frontend GIFs, screenshots, and diagrams
├── frontend/                  # Spatial canvas & studio interface (Svelte 5 + Vite + Vitest)
│   ├── src/lib/components/    # GNC Studio, model builder, training HUD, benchmark view
│   └── src/lib/physics/       # Clifford liquid network, aero audio, fluid field, VHDL export
├── engine/                    # Rust + WebAssembly Cl(3,0) core (cargo test + wasm-pack)
├── backend/                   # Development Go gateway (WebSocket/REST/gRPC) + Python worker
├── research/                  # Current and previous papers, PyTorch scripts, and offline results
└── tools/                     # Headless CAD-to-glTF conversion utilities
```

See the [research guide](research/README.md) for the current architecture paper,
validation plan, and preserved earlier manuscripts.

---

## Citation

```bibtex
@software{sensiblegeometry2026,
  author = {Oduniyi, Erick},
  title = {{SensibleGeometry}: Multimodal Spatial Computing and Geometric Neural Control Platform},
  url = {https://github.com/Intelligent-Interfaces/sensiblegeometry},
  year = {2026}
}
```

---

## References

- **Clifford Algebra to Geometric Calculus** ([Hestenes & Sobczyk, 1984](https://doi.org/10.1007/978-94-009-6292-7))
- **Liquid Time-Constant Networks** ([Hasani et al., 2021](https://ojs.aaai.org/index.php/AAAI/article/view/16936))
- **Geometric Algebra for Computer Science** ([Dorst et al., 2007](https://doi.org/10.1016/B978-0-12-374942-0.X5000-1))
- **Clifford Group Equivariant Neural Networks** ([Ruhe et al., 2023](https://arxiv.org/abs/2302.06594))

---

## License

Distributed under the **MIT License**. See [LICENSE](LICENSE) for details.
