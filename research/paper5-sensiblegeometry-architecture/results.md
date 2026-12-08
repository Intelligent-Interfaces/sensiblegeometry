# Evidence and preliminary observations

This record distinguishes checks already run from proposed experiments. P0 reproducible baseline, P1 matched cross-runtime conformance + architecture trace, P2 finite SO(3) rotation characterization, and P2 GNC-Bench v3 protocol rehabilitation + 5-seed × 20-epoch synthetic run are complete.

## P0 Reproducible baseline

Captured on **December 6, 2026** from branch `research/sensiblegeometry-architecture-validation` at commit `57a29cd6f58d378f355552fbd86151cc36146c75`. Machine-readable baseline metadata and SHA-256 build digests are retained in [`../results/paper5-architecture-validation/baseline.json`](../results/paper5-architecture-validation/baseline.json) (a versioned artifact directory separate from the archived v2 benchmark JSON).

- **Working tree at capture:** staged/modified files were documentation and research-directory organization only (`.gitignore`, `README.md`, `research/*`); no source files under `engine/`, `frontend/`, `backend/`, or `research/python/` were modified.
- **Hardware & OS:** macOS `26.6.2` (Build `25G83`), Apple M1 Pro (8 cores, 16 GiB RAM). **Accelerator note:** the host Apple M1 Pro exposes Metal/MPS to PyTorch (`torch.backends.mps.is_available() == True`), whereas the sandboxed command runner used for this P0 capture restricted GPU/Metal access (`torch.backends.mps.is_available() == False`, CPU execution). Do not assume identical accelerator availability across environments; P1/P2 harnesses must explicitly select and record `device`.
- **Runtimes & installed versions:** `rustc 1.96.0`, `cargo 1.96.0`, `wasm-pack 0.15.0`, Node `v25.9.0`, npm `11.12.1`, Go `go1.26.4 darwin/arm64`, Python `3.11.1` (resolved `sys.executable`: `/Library/Frameworks/Python.framework/Versions/3.11/bin/python3`), PyTorch `2.7.0`, NumPy `2.4.6`, JAX `0.10.2`, Flax `0.12.0`; installed frontend packages: `svelte 5.56.8`, `three 0.185.1`, `typescript 6.0.3`, `vite 8.2.0`, `vitest 4.1.10`, `svelte-check 4.7.4`.
- **Fresh Rust/WASM build (`engine/`):** `wasm-pack build --target web` completed in `0.51s` from commit `57a29cd6f58d378f355552fbd86151cc36146c75`:
  - `engine/pkg/engine_bg.wasm` SHA-256: `ade217c6fc773df636375facfa69a6e15c1c1739b8e72e98e063768666b9fdf0`
  - `engine/pkg/engine.js` SHA-256: `b33b11af58ef8865df84162784c8564012f15926758cc4e61ea3576eb37d2ae9`
- **Submission target:** IEEE SysCon 2027 (`https://edas.info/N35729`), Special Session: Engineering Decision Advantage in Complex Systems (4–8 pages, max 6 keywords; live EDAS instructions control the final deadline).

### Uncached baseline verification commands

| Working directory | Command | Result and scope |
| --- | --- | --- |
| `engine/` | `cargo test` | **PASS (2/2):** `test_e1_e2_anticommute`, `test_e1_squared_is_1` (Rust $\operatorname{Cl}(3,0)$ unit tests). |
| `frontend/` | `npm run check` | **PASS (0 errors, 8 warnings):** `svelte-check` + `tsc -p tsconfig.node.json` (8 pre-existing warnings across 4 files). |
| `frontend/` | `PYTHON=/Library/Frameworks/Python.framework/Versions/3.11/bin/python3 npm test` | **PASS (17/17 across 4 files, pinned interpreter):** `JAXExporter.test.ts` (5), `CliffordLiquidNetwork.test.ts` (6), `domainState.test.ts` (2), `JAXExporter.runtime.test.ts` (4 live JAX/Flax runtime tests). |
| repository root | `/Library/Frameworks/Python.framework/Versions/3.11/bin/python3 research/python/clifford_ltc.py` | **PASS:** PyTorch $\operatorname{Cl}(3,0)$ matrix-vs-componentwise cross-validation and `liquid_tau` conformance self-test. |
| `backend/` | `go test -count=1 -v ./...` | **PASS (7/7 subtests, uncached, `0.561s`):** `TestIsAllowedWebSocketOrigin` subtests; `sensiblegeometry-backend/proto` has no test files. |

These baseline checks do **not** establish matched numerical agreement across runtimes, browser end-to-end UI wiring, physical validity, or formal verification.

## P1 Matched cross-runtime conformance

Executed on **December 6, 2026** from clean commit `cda08432e09b94806e5cdca89b7ab408f2245cec` (containing both the harness and fixture) via `/Library/Frameworks/Python.framework/Versions/3.11/bin/python3 research/python/cross_runtime_conformance.py --output research/results/paper5-architecture-validation/p1_cross_runtime_results_cda0843.json` against [`../results/paper5-architecture-validation/p1_cross_runtime_fixture.json`](../results/paper5-architecture-validation/p1_cross_runtime_fixture.json) (SHA-256 `9726b79e...`); complete raw outputs (including all 64 basis-product outputs and multidimensional per-step residuals) are retained in [`../results/paper5-architecture-validation/p1_cross_runtime_results_cda0843.json`](../results/paper5-architecture-validation/p1_cross_runtime_results_cda0843.json). The harness refuses to overwrite existing result files unless `--overwrite` is explicitly passed (verified exit code `2`).

- **Scope & precision:** CPU execution explicitly pinned (`torch_device = cpu`, `jax_platform = cpu`). Independent first-principles $\operatorname{Cl}(3,0)$ Cayley-table reference (`float64`) vs. Rust/WASM (`f64`, SHA-256 `ade217c6...`, algebra only), TypeScript (`float64`), PyTorch (`CPU float32`), and generated Flax/JAX (`CPU float32`, all grades, `geometric_sigmoid`, no norm/dropout, raw recurrent state).
- **Predeclared tolerance:** elementwise `|a - b| <= 1e-6 + 1e-5 * |b|` against the independent `float64` reference.
- **Algebra (64 ordered basis-blade products, sign-sensitive `e31`, and 4 mixed-grade cases):** **PASS (all 4 runtimes)**
  - Max absolute residuals: Rust/WASM `0.0`, TypeScript `2.22e-16`, PyTorch `2.86e-7`, generated JAX `7.63e-7`.
- **Matched single-node Clifford LTC (2 input channels; zero-`dt`, zero-state, liquid-vs-fixed `tau` separation `0.3432`, and 5-step mixed-grade rollout):** **PASS (all 3 LTC runtimes)**
  - Max absolute residuals: TypeScript `5.55e-17`, PyTorch `5.62e-8`, generated Flax/JAX `6.73e-8`.
- **Full-adapter negative control (mutation test):** Perturbing `weights[0][1] += 1e-2` inside each runtime adapter was detected end-to-end across all three LTC adapters (`typescript_f64`: `9.70e-4`, `pytorch_cpu_f32`: `9.70e-4`, `generated_jax_cpu_f32`: `9.70e-4`).

This is a finite numerical check over the matched single-node subset on CPU, not proof of full cross-language equivalence or physical validity.

## P1 Architecture traceability and turbine walkthrough

Full traceability table (representation, state/configuration, browser workflow, evidence origin, runtime boundaries) and revision-specific Chrome `158.0.0.0` (`1440×900`, fresh WASM `ade217c6...`) turbine walkthrough are recorded in [`../results/paper5-architecture-validation/p1_architecture_trace.md`](../results/paper5-architecture-validation/p1_architecture_trace.md).

- **Verified active browser bindings:** `Dynamic Aerodynamic Feathering` preset switches domain to `Wind Turbines` (`VAWT`); `Naive PID` strategy pill dispatches `gnc:strategy-change` to `Canvas.svelte`; adding `Clifford Layer (8 nodes)` immediately updates `GNCCodeInspector` JAX output (`4-layer`, `w2` shape `(4, 8, 8)`, `HAS_DROPOUT = True`, `compute_loss`); Wind Turbines displays live `RPM` / `RPM·s` / `ms` tiles with `(LIVE SIM)` labels and visible `(Not Computed from Live Simulation)` / `(Unverified in UI)` static markers; switching to `Umbrellas` clears all live tiles to `N/A` (`UNAVAILABLE`).
- **Verified disconnected / isolated boundaries (source-traced):** `gnc:model-update` and `gnc:bind` have zero listeners under `frontend/src/` (builder layer edits update the diagram and exported JAX/JSON code, not the active 3D scene controller), and `GNCTrainingPanel.svelte` runs an isolated local `CliffordLiquidNetwork(4, 2)` loop with no weight push into `Canvas.svelte`.

## P2 Finite SO(3) rotation characterization

Executed on **December 6, 2026** from clean commit `bfe441f` via `/Library/Frameworks/Python.framework/Versions/3.11/bin/python3 research/python/rotation_characterization.py --output research/results/paper5-architecture-validation/p2_rotation_results_bfe441f.json` (CPU `float32`, `PyTorchCliffordLTCNode`). Full conventions, rotation controls, deterministic cases, and all 32 seeded random trials (`seed = 20261206`, including per-trial `tau_base`, `weights`, `bias`, `inputs`, and `state`) are retained in [`../results/paper5-architecture-validation/p2_rotation_results_bfe441f.json`](../results/paper5-architecture-validation/p2_rotation_results_bfe441f.json).

- **Rotation implementation controls (10/10 PASSED, `max_abs_error <= 2.38e-7`):** identity rotation (`0.0`), rotor norm $R\tilde{R} = 1$, six $+90^\circ$ coordinate-axis checks across vectors/bivectors/scalar/trivector, inverse round-trip, and Rodrigues $3\times 3$ matrix cross-check (`2.59e-8`).
- **Exact reproduction of preliminary counterexample:** default-initialized 1-input node, zero state, input $e_1$, $+90^\circ$ about $e_3$, `dt = 0.1` yielded fixed-parameter `max_abs_error = 0.00049999956` (and transformed-parameter `5.71e-11` on this axis-aligned permutation). Zero-degree identity control on mixed-grade nonzero state yielded `0.0`.
- **Seeded 32-trial random SO(3) sample (`seed = 20261206`, uniform axes on $S^2$, $\theta \sim \mathrm{Uniform}(0, 2\pi)$, 2-channel mixed-grade inputs, nonzero states, random parameters):**
  - **Question A — Fixed-parameter equivariance** ($F(R I \tilde{R}, R x \tilde{R}; w, b)$ vs. $R F(I, x; w, b) \tilde{R}$): `max_abs_error` min `0.00742`, median `0.03758`, p95 `0.07377`, max `0.12257` (`0%` $\le 10^{-5}$).
  - **Question B — Transformed-parameter covariance** ($F(R I \tilde{R}, R x \tilde{R}; R w \tilde{R}, R b \tilde{R})$ vs. $R F(I, x; w, b) \tilde{R}$): `max_abs_error` min `0.00136`, median `0.00752`, p95 `0.02085`, max `0.02293` (`0%` $\le 10^{-5}$).
- **Interpretation boundary:** This finite characterization establishes that the current `PyTorchCliffordLTCNode` is **not** $SO(3)$-equivariant in general (under either fixed or transformed parameters), reinforcing why Paper 5 must not claim $E(3)$ or $SO(3)$ equivariance for the implemented node. Overwrite protection verified (exit code `2`).

## P2 Synthetic GNC-Bench v3 rehabilitation and timed pilot

Rehabilitated at clean commit `3ff6477` (`research/python/dataset_loaders.py`, `research/python/benchmark_suite.py`, `research/python/gcp_launch_gnc_bench.sh`, and `research/python/test_gnc_bench_v3.py`):

- **Protocol fixes & unit tests (`7/7 PASSED` via `python3 -m unittest -v research/python/test_gnc_bench_v3.py`):**
  - Historical `research/results/gnc_bench_results.json` (v2) is protected unconditionally; new runs write to dedicated run directories under `research/results/paper5-architecture-validation/gnc_bench_v3/` and refuse accidental overwrite unless `--overwrite` is passed.
  - Fixed uniform timestamp spacing (`t[k] = k * dt`, `dt = 0.005 s`) and qualified synthetic AR(1) low-pass noise, temporal-gradient proxy features, and injected transient-pulse (class 1) / sustained-step (class 2) windows (not ERA5/Dryden or physical turbine validation).
  - Enforced three strictly disjoint splits per seed (`train`, `val`, `test`) with explicit PyTorch/NumPy seeding, validation-only frozen thresholds applied to untouched test sequences, `None` (no fake zeros) for undefined classes, and paired differences (`ttest_rel` + seeded bootstrap CI).
- **Timed pilot (`2 seeds × 5 epochs`, CPU, from clean commit `3ff6477` — AUCs from pre-`bf5e3b8` coarse-grid ROC calculation, retained for timing reference):** retained in [`../results/paper5-architecture-validation/gnc_bench_v3/pilot_3ff6477_2seeds_5ep/results.json`](../results/paper5-architecture-validation/gnc_bench_v3/pilot_3ff6477_2seeds_5ep/results.json).
  - **Runtime & memory:** `31.762 s` total (`15.902 s` seed 42, `15.859 s` seed 43; `~3.18 s` per epoch per seed across all 4 models), peak RSS `389.34 MB` on CPU (`working_tree_clean: true`).
  - **Pilot summary (5 epochs; AUCs computed under the superseded coarse-grid ROC function prior to `bf5e3b8`):** PID (2 gains) test MSE `5.311 ± 0.012` / coarse AUC `0.865` / frozen-val class-1 FAR@90%TPR `97.3%`; MLP (1,443 params) test MSE `1.914 ± 0.058` / coarse AUC `0.808` / FAR `36.0%`; NeuralODE (1,443 params) test MSE `1.710 ± 0.139` / coarse AUC `0.594` / FAR `100.0%`; CliffordLTC (16 active / 112 registered) test MSE `1.984 ± 0.018` / coarse AUC `1.000` / FAR `0.0%`.
- **Superseded 5-seed × 20-epoch run (`67fb8d0`):** [`../results/paper5-architecture-validation/gnc_bench_v3/run_67fb8d0_5seeds_20ep/results.json`](../results/paper5-architecture-validation/gnc_bench_v3/run_67fb8d0_5seeds_20ep/results.json) is retained in the tree as **superseded** (predates exact Mann-Whitney U ROC AUC, `Zero` baseline, `active_params`, and `optimizer_steps`).
- **Current 5-seed × 20-epoch synthetic run (`seeds = [42, 43, 44, 45, 46]`, CPU, from commit `bf5e3b8` with exact Mann-Whitney U ROC AUC, `Zero` baseline, `active_params`, and `optimizer_steps`):** retained in [`../results/paper5-architecture-validation/gnc_bench_v3/run_bf5e3b8_5seeds_20ep/results.json`](../results/paper5-architecture-validation/gnc_bench_v3/run_bf5e3b8_5seeds_20ep/results.json) (`266.13 s` total wall time, `384.23 MB` peak RSS).
  - **Corroborating provenance:** `script_sha256` and `dataset_loader_sha256` match commit `bf5e3b8`; imported `research/python/clifford_ltc.py` SHA-256 was `d9c78e0e0eb33859de2da941efe3715df94b17524a41d1102e1a94da86fed4b2` (unchanged since `57a29cd`). `working_tree_clean: false` in the artifact resulted solely from unstaged Paper 5 manuscript edits (`abstract.tex`, `manuscript.tex`, `manuscript.pdf`) and untracked `provenance-integration.md`; `benchmark_suite.py` now records `git.dirty_files` and `clifford_ltc_sha256` automatically on future runs.
  - **Target-prediction MSE (open-loop synthetic target error; mean ± std, 95% bootstrap CI), active/registered params, optimizer steps, and paired difference vs. `CliffordLTC`:**
    - `NeuralODE` (1,443 active, 100 steps): `1.077 ± 0.138` (`[0.963, 1.164]`), paired diff `-0.850` ($p = 2.01 \times 10^{-4}$)
    - `MLP` (1,443 active, 20 steps): `1.571 ± 0.065` (`[1.525, 1.625]`), paired diff `-0.356` ($p = 1.91 \times 10^{-4}$)
    - `CliffordLTC` (16 active on node 0 of 7; 112 registered, 100 steps): `1.926 ± 0.033` (`[1.903, 1.953]`) (reference)
    - `Zero` (0 params, 0 steps): `2.087 ± 0.031` (`[2.065, 2.111]`), paired diff `+0.161` ($p = 2.45 \times 10^{-8}$)
    - `PID` (2 gains, 0 steps): `5.347 ± 0.063` (`[5.309, 5.403]`), paired diff `+3.420` ($p = 4.33 \times 10^{-9}$)
  - **Target-dependent offline error separation (exact Mann-Whitney U ROC AUC and validation-frozen 90% TPR threshold applied to untouched test sequences; FAR is computed over class~1 transient-pulse samples only, excluding class~0 nominal samples):**
    - `Zero`: exact AUC `1.000 ± 0.000`, test FAR `0.0%` (at test TPR `100.0%`)
    - `CliffordLTC`: exact AUC `1.000 ± 0.000`, test FAR `0.0%` (at test TPR `100.0%`)
    - `MLP`: exact AUC `0.945 ± 0.022`, test FAR `31.1%` (at test TPR `99.5%`)
    - `PID`: exact AUC `0.856 ± 0.026`, test FAR `93.7%` (at test TPR `100.0%`)
    - `NeuralODE`: exact AUC `0.655 ± 0.180`, test FAR `100.0%` (at test TPR `99.9%`)
  - **Scope & diagnostic caveat:** Because the score is MSE against a synthetic target containing the injected step offset, the trivial `Zero` predictor also achieves exact AUC `1.000` and `0.0%` FAR. Event-window separation is therefore a **target-dependent offline property**, not evidence of a model-specific CliffordLTC detection advantage. In addition, `MLP` receives 20 optimizer updates vs.\ 100 for `NeuralODE`/`CliffordLTC`, and only node 0 (16 of 112 registered parameters) contributes to `CliffordLTC`'s evaluated output.

## Exploratory diagnostics

- A one-seed, one-epoch `run_single_seed(42, train_epochs=1)` diagnostic in `research/python/benchmark_suite.py` ran on Apple MPS in approximately 96.6 seconds. It returned results in memory; no benchmark result artifact was written. It is not representative evidence for full-run duration or model comparisons.

## Historical artifact

[`../results/gnc_bench_results.json`](../results/gnc_bench_results.json) is the older v2 synthetic run, not a result of the current v3 script or updated dynamics. Both `benchmark_suite.py` and `gcp_launch_gnc_bench.sh` now write exclusively to dedicated run subdirectories under [`../results/paper5-architecture-validation/`](../results/paper5-architecture-validation/) and refuse to overwrite the historical v2 artifact.
