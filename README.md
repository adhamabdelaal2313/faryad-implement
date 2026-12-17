# Faryad Quantum Hardware Audit & Live `ibm_fez` Synthetic RFQ Study

Computational reproduction of **M. Faryad (2026)**, *"A null-circuit protocol for testing hardware quantum machine learning claims"* (`arXiv:2610.41268v1`), paired with an **original 320-event live quantum hardware audit** on synthetic RFQ bond-style fill-probability data executed on IBM's 156-qubit Heron r2 processor (`ibm_fez`).

Full compiled experimental report: [`docs/Faryad_Final_Experimental_Report.pdf`](docs/Faryad_Final_Experimental_Report.pdf)

---

## Summary of Findings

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

## Live IBM Quantum Hardware Proof (`ibm_fez`)

All **17 live hardware jobs** ran on `ibm_fez` (129-qubit PQFM `longer` circuit, `3,072` CZ gates, depth `48`, `1,024` shots, TREX + Pauli twirling) with a total QPU usage of **`1,089.0s` (`18.15 min`)** across 3 free-tier IBM Quantum accounts (each strictly `< 600s` / `10.00 min`):

| Account | Jobs Run | Consumed QPU Time | Remaining Budget |
|---|---:|---:|---:|
| **Key #1** | `6` (`1` pilot + `5` audit) | `363.0s` (`6.05 min`) | `237.0s` (`3.95 min`) |
| **Key #2** | `6` | `396.0s` (`6.60 min`) | `204.0s` (`3.40 min`) |
| **Key #3** | `5` | `330.0s` (`5.50 min`) | `270.0s` (`4.50 min`) |
| **Total** | **`17` jobs** | **`1,089.0s` (`18.15 min`)** | **`711.0s` (`11.85 min`)** |

Every verifiable IBM Job ID, UTC timestamp, calibration snapshot, and `.npy` expectation array is stored under `experiments/synthetic_ibm_fez/` (`hardware_log.json`, `pilot/pilot_proof.json`, and `hardware/`).

---

## Repository Structure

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

## Reproducing Locally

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
