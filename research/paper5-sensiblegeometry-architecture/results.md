# Evidence and preliminary observations

This record distinguishes checks already run from proposed experiments. No matched cross-runtime comparison or full current benchmark has been completed yet.

## P0 Reproducible baseline

Captured on **December 6, 2026** from branch `research/sensiblegeometry-architecture-validation` at commit `57a29cd6f58d378f355552fbd86151cc36146c75`. Machine-readable baseline metadata and SHA-256 build digests are retained in [`../results/paper5-architecture-validation/baseline.json`](../results/paper5-architecture-validation/baseline.json) (a versioned artifact directory separate from the archived v2 benchmark JSON).

- **Working tree at capture:** staged/modified files were documentation and research-directory organization only (`.gitignore`, `README.md`, `research/*`); no source files under `engine/`, `frontend/`, `backend/`, or `research/python/` were modified.
- **Hardware & OS:** macOS `26.6.2` (Build `25G83`), Apple M1 Pro (8 cores, 16 GiB RAM). **Accelerator note:** the host Apple M1 Pro exposes Metal/MPS to PyTorch (`torch.backends.mps.is_available() == True`), whereas the sandboxed command runner used for this P0 capture restricted GPU/Metal access (`torch.backends.mps.is_available() == False`, CPU execution). Do not assume identical accelerator availability across environments; P1/P2 harnesses must explicitly select and record `device`.
- **Runtimes & installed versions:** `rustc 1.96.0`, `cargo 1.96.0`, `wasm-pack 0.15.0`, Node `v25.9.0`, npm `11.12.1`, Go `go1.26.4 darwin/arm64`, Python `3.11.1` (resolved `sys.executable`: `/Library/Frameworks/Python.framework/Versions/3.11/bin/python3`), PyTorch `2.7.0`, NumPy `2.4.6`, JAX `0.10.2`, Flax `0.12.0`; installed frontend packages: `svelte 5.56.8`, `three 0.185.1`, `typescript 6.0.3`, `vite 8.2.0`, `vitest 4.1.10`, `svelte-check 4.7.4`.
- **Fresh Rust/WASM build (`engine/`):** `wasm-pack build --target web` completed in `0.51s` from commit `57a29cd6f58d378f355552fbd86151cc36146c75`:
  - `engine/pkg/engine_bg.wasm` SHA-256: `ade217c6fc773df636375facfa69a6e15c1c1739b8e72e98e063768666b9fdf0`
  - `engine/pkg/engine.js` SHA-256: `b33b11af58ef8865df84162784c8564012f15926758cc4e61ea3576eb37d2ae9`
- **Submission target:** IEEE SysCon 2027 (`https://edas.info/N35729`), Academic Track (`track=140114`, 4–8 pages, max 6 keywords; earlier EDAS display showed December 8, 2026 — live EDAS instructions control).

### Uncached baseline verification commands

| Working directory | Command | Result and scope |
| --- | --- | --- |
| `engine/` | `cargo test` | **PASS (2/2):** `test_e1_e2_anticommute`, `test_e1_squared_is_1` (Rust $\operatorname{Cl}(3,0)$ unit tests). |
| `frontend/` | `npm run check` | **PASS (0 errors, 8 warnings):** `svelte-check` + `tsc -p tsconfig.node.json` (8 pre-existing warnings across 4 files). |
| `frontend/` | `PYTHON=/Library/Frameworks/Python.framework/Versions/3.11/bin/python3 npm test` | **PASS (17/17 across 4 files, pinned interpreter):** `JAXExporter.test.ts` (5), `CliffordLiquidNetwork.test.ts` (6), `domainState.test.ts` (2), `JAXExporter.runtime.test.ts` (4 live JAX/Flax runtime tests). |
| repository root | `/Library/Frameworks/Python.framework/Versions/3.11/bin/python3 research/python/clifford_ltc.py` | **PASS:** PyTorch $\operatorname{Cl}(3,0)$ matrix-vs-componentwise cross-validation and `liquid_tau` conformance self-test. |
| `backend/` | `go test -count=1 -v ./...` | **PASS (7/7 subtests, uncached, `0.561s`):** `TestIsAllowedWebSocketOrigin` subtests; `sensiblegeometry-backend/proto` has no test files. |

These baseline checks do **not** establish matched numerical agreement across runtimes, browser end-to-end UI wiring, physical validity, or formal verification.

## Exploratory diagnostics

- A one-seed, one-epoch `run_single_seed(42, train_epochs=1)` diagnostic in `research/python/benchmark_suite.py` ran on Apple MPS in approximately 96.6 seconds. It returned results in memory; no benchmark result artifact was written. It is not representative evidence for full-run duration or model comparisons.
- A focused PyTorch check at the baseline revision used one initialized node, zero state, input `e1`, a 90-degree rotation about `e3`, and `dt=0.1`. The maximum component difference between the rotated output and output for the rotated input was approximately `0.00049999956`. This is a fixed-parameter counterexample for that case, not a characterization of all configurations. The exploratory harness and raw output were not retained, so reproduce and record a controlled sweep before citing it as an experimental result.

## Historical artifact

[`../results/gnc_bench_results.json`](../results/gnc_bench_results.json) is the older v2 synthetic run, not a result of the current v3 script or updated dynamics. The current benchmark and cloud launcher both target that filename; do not run them against it without first changing their output handling. All new Paper 5 artifacts are written under [`../results/paper5-architecture-validation/`](../results/paper5-architecture-validation/) to prevent collision.
