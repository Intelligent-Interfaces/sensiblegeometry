# Section 3: Preregistered Expanded Event Benchmark Protocol

**Date:** December 7, 2026  
**Status:** Preregistered design (before pilot execution)  
**Scope:** Synthetic offline/online observable-sensor forecasting-residual benchmark. Results from this benchmark do **not** claim real-world wind-turbine, UAV, or closed-loop control performance.

---

## 1. Detection Regime
- **Regime:** **Forecasting-residual detection** — label-free model training on nominal sequences, paired with **labeled validation threshold calibration** (explicitly *not* fully unsupervised detection).
- **Label access (identical across all methods):**
  - **Train split:** Nominal-only sequences; no event labels used during training.
  - **Validation split:** Independent mixture of nominal-only, transient-pulse, and sustained-shift sequences; event labels used *only* to freeze the scalar decision threshold $\tau_{\text{val}}$ targeting 80% TPR on sustained-event samples.
  - **Test split:** Held-out independent mixture of nominal-only, transient-pulse, and sustained-shift sequences; never used for preprocessing, training, or threshold selection.

---

## 2. Intended Decision and Classes
- **Decision:** Online per-sample detection of a **sustained wind-shift event** (`label = 2`, positive class) against:
  - **Nominal conditions** (`label = 0`, primary negative class), and
  - **Transient wind pulses** (`label = 1`, separate difficult negative class).
- **Causal scoring:** At each step $t$, each forecaster predicts $\hat{x}_{t+1} = f(x_{\le t})$ using only observable measurements up to time $t$. After $x_{t+1}$ arrives, the raw residual is $s_{t+1} = \|\hat{x}_{t+1} - x_{t+1}\|_2^2$, smoothed with a fixed causal EWMA ($\alpha = 0.2$):
  $$\bar{s}_{t+1} = \alpha s_{t+1} + (1 - \alpha)\bar{s}_t.$$

---

## 3. Observable Inputs and Sequence Generator
- **Observable sensor vector:** $x_t = [\text{pos\_err}_t,\; \text{vel\_err}_t,\; \text{wind\_obs}_t] \in \mathbb{R}^3$. No oracle target or event label is ever passed to any model.
- **Time grid:** Identical across train, validation, and test splits (`duration_sec = 4.0`, `dt = 0.02`, $T = 200$ steps) to eliminate duration-mismatch artifacts.
- **Randomized event distributions (no fixed clock schedule, deliberate class overlap):**
  - **Ambient dynamics:** Coupled damped oscillator (`pos_err`, `vel_err`) driven by AR(1) ambient wind turbulence ($\phi = 0.92$, $\sigma_w = 0.35$) plus independent per-channel Gaussian sensor noise ($\sigma_{\text{pos}} = 0.15$, $\sigma_{\text{vel}} = 0.20$, $\sigma_{\text{wind}} = 0.25$).
  - **Nominal-only sequences:** Ambient dynamics only (`label = 0` for all $t$).
  - **Transient-pulse sequences:** 1 short pulse per sequence with $t_0 \sim \text{Uniform}(0.6, 3.2)\,\text{s}$, duration $d \sim \text{Uniform}(0.06, 0.20)\,\text{s}$ (3–10 steps), magnitude $m \sim \text{Uniform}(0.8, 2.2)$ with random sign (`label = 1` during pulse).
  - **Sustained-shift sequences:** 1 sustained shift per sequence with $t_0 \sim \text{Uniform}(0.6, 2.4)\,\text{s}$, duration $d \sim \text{Uniform}(0.80, 1.40)\,\text{s}$ (40–70 steps), magnitude $m \sim \text{Uniform}(0.7, 2.0)$ with random sign (`label = 2` during shift).
  - Because transient and sustained magnitudes overlap ($[0.8, 2.2]$ vs. $[0.7, 2.0]$) and onset times are randomized, neither a clock shortcut nor a single-step magnitude threshold can trivially separate the classes.

---

## 4. Models, Controls, and Parameter Accounting
All models consume the exact same causal observable stream $x_t$ (standardized using nominal training mean/std only):

| Model | Type | Active / Registered Params | Optimizer Steps |
| --- | --- | --- | --- |
| `ConstantScore` | Trivial control (outputs constant `0.0`) | `0 / 0` | `0` |
| `TimeWindowControl` | Interior time-window clock control (`1 - |2 * t_norm - 1|`) | `0 / 0` | `0` |
| `InputNormDetector` | Input-only statistical control (EWMA of $\|\tilde{x}_t\|_2^2$) | `0 / 0` (6 fit stats) | `0` |
| `PersistenceForecaster` | Observable-sensor forecast ($\hat{x}_{t+1} = x_t$) | `0 / 0` | `0` |
| `MLPForecaster` | Non-geometric 1-step MLP (`3 -> 16 -> 3`) | `115 / 115` (grad-verified) | Matched to CliffordLTC |
| `CliffordLTCForecaster` | `PyTorchCliffordLiquidNetwork(num_nodes=1, inputs_per_node=1)` reading vector grades `[e1, e2, e3]` directly | `11 / 16` (grad-verified) | Matched to MLPForecaster |

---

## 5. Metrics, Detection Delay, and Uncertainty
- **Thresholded metrics (at frozen $\tau_{\text{val}}$):**
  - `test_sustained_tpr`: sensitivity on sustained-shift samples (`label = 2`).
  - `test_nominal_far`: false-alarm rate on nominal samples (`label = 0`).
  - `test_transient_far`: confusion rate on transient-pulse samples (`label = 1`).
- **Threshold-free ranking metrics (exact Mann-Whitney U with tie handling; `null` if either class is absent):**
  - `auc_sustained_vs_nominal`: positive = `label 2`, negative = `label 0`.
  - `auc_sustained_vs_transient`: positive = `label 2`, negative = `label 1`.
- **Online detection delay (on sustained-shift sequences):**
  - First step $t \ge t_{\text{onset}}$ inside the sustained window where $\bar{s}_t \ge \tau_{\text{val}}$.
  - Report `missed_event_rate` (fraction of sustained-shift sequences never detected during the event) and `median_detection_delay_sec` over detected events (`null` if zero events detected).
- **Uncertainty & seed hygiene:** Retain per-sequence scores, labels, event metadata, peak RSS memory (`peak_rss_mb`), and per-seed metrics; summarize across independent seeds with `ddof=1` std and seeded bootstrap 95% CI, returning `null` whenever $n < 2$. Sequence seeds are derived via `SHA-256("gnc-event-v1:<split>:<base_seed>:<idx>")` to prevent cross-split or cross-run overlap. Seeds `42, 43, 44` (pilot) and `7123` (smoke test) are excluded from any final evaluation.
