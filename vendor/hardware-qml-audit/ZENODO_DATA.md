# hardware-qml-audit: hardware outputs and data tables (ibm_fez, 129 qubits)

Data for "A null-circuit protocol for testing hardware quantum machine learning claims" (M. Faryad, 2026).
Code: https://github.com/muf148/hardware-qml-audit

Two archives: `hardware-qml-audit-data-v1.0-tables.zip` (event, feature and noiseless tables, pre-registration,
results) and `hardware-qml-audit-data-v1.0-hardware.zip` (every hardware job). Unzip both in the repository folder;
each holds part of an `outputs/` folder. Contents:

- `events.csv`, `features.csv`: 4,000 events of a public fill-probability task built from Binance USD-M futures
  public data (Sep 1-8, 2026; 8 contracts), with touch-fill labels and 216 features. `label_rule.json`: quote
  distance and horizon.
- `hw_events.npy`: the 1,000 events run on hardware (125 per market day). `J_all.npy`: scaled features (feature-map angles).
- `noiseless_*.npy`: exact noiseless features of the "longer", "shorter" and null circuits on a 129-qubit chain.
- `chains129.json`: the 129-qubit chain of ibm_fez.
- `prereg/`: the frozen pre-registration (schedule, plan, emulator predictions, baselines). SHA-256 of these files
  plus the analysis code: 3eb1668a2cbd0ff3bd698c025657aedf137ed9cba82e75747970668648e85a8e.
- `hardware/`: every job run on ibm_fez, Oct 19-26, 2026. `log.json` lists each job's IBM job ID, calibration
  stamp, rows (event and arm), billed time and timestamps. `s{session}_j{job}_evs.npy` and `_std.npy` hold the
  estimated expectation values and standard errors, shape (rows, 3 bases, 129 qubits). `calibration_session*.json`
  hold the device properties at each submission. `log_before_override.json` is the log as it stood before the
  documented deviation from the budget rule (null arm kept in full).
- `results_*`: results of the pre-registered analysis (H5) and the exploratory checks (H6).
- Baseline tables: `baselines_pool.csv`, `prereg_baselines.csv`, `prereg_predictions.csv`.

License: CC BY 4.0. Event tables derived from Binance public data (data.binance.vision).
