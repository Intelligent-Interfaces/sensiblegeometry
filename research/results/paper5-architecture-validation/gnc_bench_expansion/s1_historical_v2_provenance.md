# Section 1: Historical GNC-Bench v2 Provenance and Uncertainty Record

**Date:** December 7, 2026  
**Archived Artifact Inspected:** [`research/results/gnc_bench_results.json`](../../gnc_bench_results.json) (preserved untouched)  
**Repository History Inspected:** `git log -- research/results/gnc_bench_results.json research/python/clifford_ltc.py research/python/benchmark_suite.py`

---

## 1. Forensic Provenance Table

| Protocol Detail | Evidence in Archived v2 JSON / Git History | Status |
| --- | --- | --- |
| **Suite & version** | `"suite_name": "GNC-Bench Publication Benchmark Suite v2"`, `"version": "2.0 (genuine)"` | Recorded in JSON |
| **Generating source commit** | First added in commit `27f898f`, which simultaneously added `benchmark_suite.py` labeled **v3** (`100` epochs). No v2 script exists in Git history. | **Unknown** |
| **Run command, hardware, device, wall time** | Not recorded in `gnc_bench_results.json` or commit `27f898f`. | **Unknown** |
| **Seeds & training budget** | `"num_seeds": 10`, `"train_epochs": 50`; 10 values in `per_seed_mses`. Exact seed integers and RNG initialization policy are not recorded in JSON. | Partially known (counts recorded; exact seeds **unknown**) |
| **Dataset, target, time grid, & event labels** | Not recorded in `gnc_bench_results.json`. The archived v2 JSON reports `PID mse_mean = 2.046`, whereas the sibling `benchmark_suite.py` committed in `27f898f` produces `~5.35`; this inconsistency shows `27f898f`'s script cannot reproduce v2, while v2's actual dataset, target, and PID implementation remain unrecoverable. | **Unknown** |
| **Data split & threshold selection** | Not recorded in `gnc_bench_results.json`, and the v2 generating script is absent from Git history. | **Unknown** |
| **LTC dynamics** | Not recorded in `gnc_bench_results.json`. Although `clifford_ltc.py` in `27f898f` used fixed `self.tau_base` decay (predating `d8a17f5`), it cannot be proven which revision or working tree generated `gnc_bench_results.json`. | **Unknown** |
| **PID parameter count** | JSON records `"params": 14`. How those 14 parameters were defined or used in v2 is not recorded (for context only, the sibling `27f898f` v3 script used 2 scalar gains and hardcoded `14`). | Recorded in JSON; implementation **unknown** |
| **CliffordLTC parameter count** | JSON records `"params": 112`. How many parameters were active in v2's readout is not recorded (for context only, `27f898f`'s v3 script registered 112 parameters and read out 16 from node 0). | Recorded in JSON; active count **unknown** |
| **Metrics** | `mse_mean`, `mse_std`, `bootstrap_ci_95`, `far_at_{50,80,90,95}pct_tpr_{mean,std}`, `welch_t_stat`, `welch_p_value`, `roc_curves`, and `ablations`. | Recorded in JSON |

---

## 2. Section 1 Gate Determination

Because the v2 generating script, exact source revision, dataset/target definition, split protocol, seed list, and execution environment are all **unknown** (and the archived v2 `PID` MSE of `2.046` is inconsistent with the sibling `benchmark_suite.py` in `27f898f`), **a literal reproduction of `gnc_bench_results.json` cannot be claimed**, and internal implementation details of v2 cannot be inferred from later scripts.

Therefore, `gnc_bench_results.json` is retained untouched strictly as an **unreproducible historical artifact**, and **Section 2** proceeds with a clean, **matched revision comparison** between the exact committed pre-`liquid_tau` (`27f898f`) and post-`liquid_tau` (`HEAD`) `PyTorchCliffordLiquidNetwork` implementations under a single shared, versioned synthetic diagnostic protocol.
