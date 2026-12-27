# Synthetic RFQs on IBM Fez

Open **docs/rfq480/RFQ480_IEEE.pdf** for the IEEE conference paper and **docs/rfq480/RFQ480.pdf** for the detailed supplement and logs. Both LaTeX sources and all vector figures are in the same directory.

Eight IBM Estimator jobs produced 387 projection values per request for 480 synthetic requests for quote (RFQs). Each job contains 60 requests. This extension uses a random assignment to jobs. The 320 requests and pilot rows in the previous experiment were excluded. There are no zero-input or chronological controls here.

The 480 × 387 file **pqfm.csv** contains only measurements. The row number is the event number, starting at zero. Every column has a matching uncertainty in **standard_errors.csv**. The two .npy matrices store the same data. The 387 columns are X000 to X128, Y000 to Y128, then Z000 to Z128. IBM returned expectation values and standard errors. There are no individual shot bitstrings in this Estimator output.

## Check one example

Event 190 comes from line 674 of the synthetic CSV, counting the header as line 1. It went to job dcoda3u3bgfs73dvvis0, batch 8, row 14 in that job (starting at zero). Its first measurement X000 was -0.05462822 with standard error 0.04308368. The observed target was 0 and the hardware-feature model gave 0.000072 as the estimated probability of class 1.

To check another example, open notebook 02 and change the event number. Use **trace_predictions.csv** for the lookup from source line to job, row, label and zero-gap predictions. Blank predictions are expected in the initial training period.

## Billing

IBM charged 528 seconds (8 min 48 s) in total. The last collected balances add to 183 seconds (3 min 3 s). About 26.8 minutes elapsed from the first job creation to the final completion, including queues and interruptions. All job timestamps in jobs.csv are in UTC. Calibration timestamps carry a local offset.

```
 batch  key               job_id  qpu_seconds  after_s
     1    1 dcocum1kg2os73errmjg         66.0      171
     4    1 dcod0dkf4m3s73clnv30         66.0      105
     3    2 dcod0sm3bgfs73dvv760         66.0      138
     7    1 dcod5ucs3rfc73bhp0o0         66.0       39
     6    2 dcod66e3bgfs73dvvepg         66.0       72
     2    3 dcod6csf4m3s73clo73g         66.0      204
     5    3 dcod8rhkg2os73ers530         66.0      138
     8    3 dcoda3u3bgfs73dvvis0         66.0       72

     start_s  jobs  charged_s  left_s
key
1        237     3      198.0      39
2        204     2      132.0      72
3        270     3      198.0      72
```

The initial account check timed out before any submission. The launcher was changed to connect to each account as needed. A later submission attempt for batch 7 failed without an ID. The IBM history and tag search showed no matching job, and usage had not changed. The unaccepted attempt was preserved. One successful job for that batch appears above. Separate verification queries initially mishandled blank lines between account entries. The reader was corrected and the verification repeated. The time-ordered record is execution.log. The hardware notebook was resumed and prints previously collected results for the early jobs.

## Results

Faryad's original projection circuit used here has 129 qubits, four steps and 1,536 data rotations. It compiled to 3,072 CZ gates at two-qubit depth 48. Each request supplies 84 scaled inputs without its outcome. The 1,024-shot setting, Pauli twirling and readout correction were checked in returned metadata.

The median correlation between measured and simulated values of the same feature across requests was 0.3627. This compares the signal from one request to the next. The simulation is a Pauli propagation approximation with a 1e-6 cutoff. Two rows were also evaluated by exact light-cone simulation. The largest discrepancy on those two rows was 9.04e-06. The simulated values are stored separately.

AUC measures how often the model ranks a positive outcome above a negative one, with half credit for ties. At zero gap the measured features scored 0.6126, versus 0.7605 from the original inputs. Combining both gave 0.7302. These figures describe this sample. There is no claim of reproducing the Binance scores or establishing a quantum advantage.

```
     input  gap_days   n  pooled_auc  difference_vs_classical
 classical         0 290      0.7605                   0.0000
simulation         0 290      0.7667                   0.0062
  hardware         0 290      0.6126                  -0.1479
  combined         0 290      0.7302                  -0.0303
 classical         1 233      0.6629                   0.0000
simulation         1 233      0.7500                   0.0871
  hardware         1 233      0.5798                  -0.0831
 classical         2 176      0.7527                   0.0000
simulation         2 176      0.7921                   0.0394
  hardware         2 176      0.6131                  -0.1396
```

At each step, Faryad's rolling backtest selects logistic regression or XGBoost using training data. It uses the last 173 eligible observations and predicts the next block of up to 19 requests. Rows with a gap of one or two days exclude recent information and have different test sets. Compare within the same gap. The full-file scaling uses the distribution of later inputs, as in the earlier study. This is a retrospective analysis.

## Files and checks

Open **experiments/rfq480/notebooks.html** for the four executed notebooks in one offline page. Expand a Python cell to see the code. The original Jupyter notebooks are in the notebooks folder.

1. **RFQ480_01_Hardware.ipynb** shows the event schedule, the encoding and the actual job IDs. The live code is in scripts/rfq480.py. Running the notebook normally only opens the saved data.
2. **RFQ480_02_Verification.ipynb** checks the downloaded IBM circuits, submitted parameters, physical qubits, projection values and uncertainties. There are 40,320 submitted values and 185,760 measured values. The separate readback script retrieved finished jobs by ID. verification.csv lists the checks.
3. **RFQ480_03_Backtest.ipynb** checks the actual training and prediction windows. Set refit to True for local retraining. The saved pred files give each fitted model family, training range, test row, probability and target.
4. **RFQ480_04_Diagnosis.ipynb** tests possible explanations for the observed performance gap. These extra checks were designed after the main experiment. Using one fixed logistic regression, ideal features scored 0.761 AUC, simulated 1,024-shot samples averaged 0.711 over 30 trials and the IBM features scored 0.631. The uncertainty in 290 of 387 hardware columns exceeded the variation of that column across ideal RFQs. Job identity was predictable from the measurements, but removing training-estimated job averages did not restore predictive accuracy. These checks cannot uniquely separate measurement noise, device effects and model selection.
5. **X.csv**, **angles.csv**, **scaling.csv** and **gates.csv** connect the input columns to rotation parameters. J.npy stores scaled couplings. The gates multiply these by their listed coefficients. The QPY files store the logical and compiled circuits.
6. Each **job** directory holds rows.csv, submitted.npy, calibration.json, the first downloaded evs.npy and std.npy, metadata, IBM billing metrics and a local record. The ibm_ files contain the independent second downloads. ibm_native.npz preserves IBM's 387 by 60 array order. Compare its transpose with the corresponding 60 rows after flattening the axis and qubit dimensions. ibm_properties.json records the device properties reported for the job.
7. **design.json** lists seeds, feature names, qubit layout and hashes. The portable copy includes only the needed pilot indices and chain in prior_subset.json. Its source digest identifies the original private pilot record. IBM credentials and account resource identifiers are excluded. Job identifiers and the synthetic dataset are included for review.

The upstream code is Muhammad Faryad's hardware-qml-audit, included under its MIT license. The circuit, scaling, simulation and rolling evaluation call the supplied hsbcrep modules. The cohort, 84-input adaptation, job assignment, checks and packaging are specific to this experiment. This data-only extension cannot test null-circuit leakage or job-purged null replay.

## Rechecking locally

Extract the full archive, preserving directories. The executed notebooks can be read directly. For execution use Python 3.11 with the versions in requirements-review.txt. Run the notebooks in order without enabling live mode. The offline checks need no IBM credentials. Before rerunning any notebook, verify the archive files with python scripts/rfq480_integrity.py from the extracted project folder.
