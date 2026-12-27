# Quantum feature maps for fill prediction on IBM Fez

[**IEEE conference paper (PDF)**](docs/rfq480/RFQ480_IEEE.pdf) · [Technical supplement and logs](docs/rfq480/RFQ480.pdf) · [LaTeX and figures](docs/rfq480) · [Evidence and logs](experiments/rfq480) · [Job ledger](experiments/rfq480/jobs.csv)

This repository contains a reproduction of [Muhammad Faryad's analysis](docs/2610.41268v1.pdf) using his archived Binance results and two independent IBM hardware experiments on synthetic requests for quote (RFQs).

## RFQ480 results · 27 December 2026

Eight jobs on `ibm_fez` measured 480 new requests using 129 qubits. Each request produced 387 expectation values and their standard errors. IBM billed **528 seconds**. A second retrieval by job ID matched all 40,320 input values and all 185,760 estimates and standard errors.

![Zero-gap AUC in the archived Binance run and both synthetic RFQ runs](docs/rfq480/figures/cohorts.png)

| Zero-gap test AUC | Faryad / Binance | RFQ320 | RFQ480 |
|---|---:|---:|---:|
| Test requests | 640 | 203 | 290 |
| Original inputs | 0.5830 | 0.7104 | 0.7605 |
| Ideal circuit | 0.5926 | 0.7067 | 0.7667 |
| Randomized hardware | 0.5697 | 0.5567 | 0.6126 |
| Original + hardware | — | 0.6289 | 0.7302 |

Compare models within each cohort. The latest experiment measured randomized hardware features only. The earlier studies included chronological and zero-input controls. RFQ480 used an approximate noiseless reference, checked against exact calculations on two requests.

Hardware alone scored 0.1479 below the original inputs on the same 290 predictions. In 290 of 387 feature columns, measurement uncertainty exceeded the simulated variation across requests. An eight-class classifier identified job membership with 100% accuracy on held-out rows from the same jobs. This does not by itself establish outcome leakage. See the report for sampling trials, the job-centering check, test-day sensitivity and limitations.

### Review the evidence

1. [Hardware notebook](notebooks/RFQ480_01_Hardware.ipynb) and [execution log](experiments/rfq480/execution.log), including the failed submission and reconciliation for batch 7.
2. [Verification notebook](notebooks/RFQ480_02_Verification.ipynb), [measurement matrix](experiments/rfq480/pqfm.csv), [standard errors](experiments/rfq480/standard_errors.csv) and [event-to-job trace](experiments/rfq480/trace_predictions.csv).
3. [Backtest notebook](notebooks/RFQ480_03_Backtest.ipynb), [analysis log](experiments/rfq480/analysis.log) and [all AUC results](experiments/rfq480/scores.csv).
4. [Diagnostic notebook](notebooks/RFQ480_04_Diagnosis.ipynb), [sampling trials](experiments/rfq480/diagnostic_trials.csv) and [job identification](experiments/rfq480/diagnostic_job_identification.csv).

Download the [offline reading copy](experiments/rfq480/notebooks.html) to view all four executed notebooks without running Python. For local checks use Python 3.11 from the repository root.

```sh
python -m pip install -r experiments/rfq480/requirements-review.txt
python scripts/rfq480_verify.py
python docs/rfq480/figures.py
```

These checks use saved records and require no IBM credentials. [Report build instructions](docs/rfq480/README.md) cover compilation and data sources. The live launcher is separate and can consume QPU time.

## Earlier experiments · 17 December 2026

[Original 320-event report and archived Binance reproduction](docs/Faryad_Final_Experimental_Report.pdf)


### Earlier findings

| Metric / Dimension | Exp. A: Binance Reproduction (Colab) | Exp. B: Synthetic RFQs (Live `ibm_fez`) |
|---|---|---|
| **Dataset & Test Cohort** | Binance USD-M futures (`1,000` events, `216` features, `640` test) | Synthetic RFQ data (`320` events, `84` features, `203` test) |
| **Quantum Hardware Source** | Author's archived `ibm_fez` runs (`16` jobs, `49.1 min` QPU) | Original live `ibm_fez` runs (`1` pilot + `16` audit = `17` jobs, `18.15 min` QPU) |
| **Classical Baseline AUC (0d)** | `0.583` | `0.710` (`95% CI: 0.634–0.779`) |
| **Noiseless PQFM Sim AUC (0d)** | `0.593` | `0.707` (`95% CI: 0.634–0.774`; CUDA vs. LightCone `max_diff = 4.00e-15`) |
| **Random Hardware `R` AUC (0d)** | `0.570` (`-0.013` vs. classical) | `0.557` (`-0.154` vs. classical, `CI: -0.258 to -0.057`) |
| **Chronological Hardware `C` AUC (0d)** | `0.562` | `0.519` (`95% CI: 0.440–0.595`) |
| **Zero-Data Null `N` AUC (0d)** | `0.511` (`CI vs 0.5: -0.037 to +0.057`) | `0.485` (`CI vs 0.5: -0.096 to +0.068`) |
| **Hardware vs. Noiseless Fidelity (`R`)** | `0.392` median feat corr (`0.616` slope) | `0.355` median feat corr (`0.926` overall corr, `0.597` slope) |
| **Job-Within-Session ID AUC** | `N = 1.000` vs. `Classical = 0.532` | `N = 1.000`, `R = 1.000` vs. `Classical = 0.425` (`d' = 18.9–25.2`) |
| **Outcome-Sorted Null Replay** | `0.778` (standard) → `0.514` (job-purged) | `0.706` (standard) → `0.398` (job-purged) |

---

### RFQ320 hardware evidence (`ibm_fez`)

All **17 live hardware jobs** ran on `ibm_fez` (129-qubit PQFM `longer` circuit, `3,072` CZ gates, depth `48`, `1,024` shots, TREX + Pauli twirling) with a total QPU usage of **`1,089.0s` (`18.15 min`)** across 3 free-tier IBM Quantum accounts (each strictly `< 600s` / `10.00 min`):

| Account | Jobs Run | Consumed QPU Time | Remaining Budget |
|---|---:|---:|---:|
| **Key #1** | `6` (`1` pilot + `5` audit) | `363.0s` (`6.05 min`) | `237.0s` (`3.95 min`) |
| **Key #2** | `6` | `396.0s` (`6.60 min`) | `204.0s` (`3.40 min`) |
| **Key #3** | `5` | `330.0s` (`5.50 min`) | `270.0s` (`4.50 min`) |
| **Total** | **`17` jobs** | **`1,089.0s` (`18.15 min`)** | **`711.0s` (`11.85 min`)** |

Every verifiable IBM Job ID, UTC timestamp, calibration snapshot, and `.npy` expectation array is stored under `experiments/synthetic_ibm_fez/` (`hardware_log.json`, `pilot/pilot_proof.json`, and `hardware/`).

---

### Earlier experiment files

```text
Faryad/
├── README.md
├── .gitignore
├── docs/
│   ├── 2610.41268v1.pdf                     # Reference paper (Faryad, 2026)
│   ├── Faryad_Final_Experimental_Report.pdf # 5-page report with Exp. A, Exp. B & 17-job ledger
│   ├── Faryad_Codebase_Guide.pdf            # Reference guide to upstream hsbcrep modules
│   └── Faryad_3Person_Code_Division.pdf     # Team task split guide
├── data/
│   ├── fgp_regime_c_faryad_ready.csv        # Synthetic RFQ dataset (4,136 events, 84 features)
│   └── fgp_regime_c_faryad_ready.parquet
├── notebooks/
│   ├── Faryad_Binance_Colab.ipynb           # Colab runner for Experiment A (Binance H5 & H6)
│   ├── Phase3_Colab.ipynb                   # Colab GPU/CPU runner for Phase 3 noiseless + H5/H6
│   └── Phase3_Colab_Results.ipynb           # Executed Colab output notebook
├── scripts/
│   ├── phase0_check.py                      # Local classical baseline + read-only IBM key check
│   ├── phase1_pilot.py                      # 24-row live ibm_fez pilot (Key #1)
│   ├── phase2_hardware.py                   # 16-job (320-event) live ibm_fez audit
│   ├── phase3_colab.py                      # Portable noiseless PQFM + H5/H6 audit + plots
│   └── build_final_report_pdf.py            # Rebuilds docs/Faryad_Final_Experimental_Report.pdf
├── experiments/
│   ├── binance_reproduction/                # Experiment A outputs (Colab H5 & H6)
│   └── synthetic_ibm_fez/                   # Experiment B raw IBM .npy files, calibrations, logs & results
└── vendor/
    └── hardware-qml-audit/                  # Upstream repository (muf148/hardware-qml-audit)
```

---

### Reproducing the earlier results

1. **Rebuild the final PDF report** from archived outputs (no QPU time required):
   ```bash
   python scripts/build_final_report_pdf.py
   ```
2. **Re-run Phase 3 statistical analysis & plots locally** (uses saved `experiments/synthetic_ibm_fez/noiseless_320.npy` and `hardware/*.npy`):
   ```bash
   python scripts/phase3_colab.py --root .
   ```
3. **Re-running live IBM hardware phases (`phase0_check.py` → `phase2_hardware.py`):**
   IBM Quantum API tokens are strictly excluded from version control (`.gitignore`). To run against live hardware, place your tokens (one per line) in a local `api ibm.txt` file in the repository root.
