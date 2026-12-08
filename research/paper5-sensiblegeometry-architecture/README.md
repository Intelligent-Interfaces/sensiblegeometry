# Paper 5: SensibleGeometry architecture

**Status:** working draft, ready for Section 6 manuscript integration. P0 baseline, P1 matched cross-runtime conformance + architecture trace, P2 finite SO(3) rotation characterization, and P2 rehabilitated GNC-Bench v3 (unit tests, pilot, and 5-seed × 20-epoch synthetic run) are recorded in [`results.md`](results.md). Target venue: IEEE SysCon 2027 Special Session on Engineering Decision Advantage in Complex Systems (4–8 pages; verify final deadline in EDAS before submission).

`manuscript.tex` and `abstract.tex` are the canonical sources. Build from this directory with `TEXINPUTS=../: pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex` twice; the build requires the LaTeX `microtype` package. The IEEE bibliography column break may need adjustment after further edits. The conference workspace links to this directory rather than maintaining a second copy.

The [R companion notebook](notebooks/primer-and-paper-checks.ipynb) contains introductory exercises and read-only checks of selected `manuscript-002.pdf` results against retained artifacts. It requires the R Jupyter kernel, the R `jsonlite` package, `pdfinfo`, and `pdftotext`; see the notebook for its scope and directory setup.

## Validation work

Check items only after retaining the specified evidence and reviewing the resulting claims. A failure is an outcome to report, not a reason to discard the experiment.

### Submission-priority

- [ ] **Cross-runtime contract:** define the shared single-node subset, component ordering, product orientation, explicit inputs, weights, bias, initial state, time step, dtype and tolerance. Match TypeScript and PyTorch; include generated JAX only where its configuration can represent the same operation. Compare independent zero-step, nonzero-state, all-grade, multi-input, and multi-step cases, report per-component residuals and preserve fixtures, commands, versions and raw outputs. Verify Rust algebra separately; do not imply that it executes this LTC.
- [ ] **Reproducibility:** record the exact code revision, environment, commands, and generated outputs for every reported experiment. Distinguish source-level inspection, automated tests, and measured results. Record any uncommitted changes affecting execution.
- [ ] **Architecture and interface evidence:** verify which builder, training, scene, code-export and display paths are actually connected at the revision used in the paper. Distinguish illustrative plots, live simulation, historical offline results and proposed provenance. Do not equate unit tests with end-to-end UI verification.
- [ ] **Rotation characterization:** define rotor and vector/bivector/state transformations and whether weights are fixed or transformed. Test representative rotations, baselines, states and parameters; report residual distributions, maxima and tolerances. A finite sample cannot prove SO(3) equivariance. The preliminary counterexample is documented in [results](results.md).
- [ ] **Paper and submission:** integrate only traceable results; check references, author details, accessible figures, page count, EDAS abstract length and current conference instructions. Do not claim a standard-conformant architecture description without assessment.

### Synthetic benchmark

- [ ] **Preserve artifacts:** prevent the v3 script and cloud launcher from overwriting the historical v2 JSON; use distinct, versioned output locations and retain raw per-seed data.
- [ ] **Define the task:** accurately describe the synthetic target and injected event classes. The generator does not load ERA5, and temporal-gradient proxies are not spatial vorticity or divergence. Resolve sampling-time and feature conventions before making physical claims.
- [ ] **Evaluation protocol:** seed data generation and model initialization, use paired seeds, choose detection thresholds on separate validation sequences, and evaluate untouched test sequences. Define metrics, baselines and uncertainty before the full run.
- [ ] **Pilot and execute:** time a representative multi-epoch pilot on the intended device before estimating the full run; record configuration, dependencies, hardware, commit, raw outputs and failures. Compare only compatible revisions and configurations.

### Separate application studies

- [ ] **Bearing prognostics:** identify an accessible IMS or FEMTO dataset and its provider, terms, channels and target; design leakage-free splits by bearing or run, baselines and task-specific metrics. Do not treat this as turbine-control validation.
- [ ] **Wind drivetrain:** identify a specific public or otherwise accessible NREL-related run-to-failure dataset and verify access, content, labels and suitability before designing a study.
- [ ] **Environmental early warning:** choose a dataset and decision task, define labels, lead time and false-alarm metrics, and seek domain-scientist validation. Seasonal transients are not automatically bifurcations.

These are proposed work items, not scheduled studies or completed results.
