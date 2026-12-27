# Projected quantum features on IBM Fez

[Read the 15-page report](RFQ480.pdf) · [LaTeX source](RFQ480.tex) · [Vector figures](figures) · [Job ledger](../../experiments/rfq480/jobs.csv)

The report compares the Binance reproduction, the 320-event synthetic audit and the 480-event hardware extension. The latter measured each event once, with randomized job assignment. Null replay results come from the earlier controlled experiments.

## Rebuilding the report

From the repository root, use Python 3.11 with [the review dependencies](../../experiments/rfq480/requirements-review.txt). The figures and ledger use saved experiment records. They require no IBM credentials.

```sh
python docs/rfq480/figures.py
cd docs/rfq480
tectonic RFQ480.tex
```

The generated tables, plot PDFs and wrapped log excerpts are included. To edit on Overleaf, upload this directory, select `RFQ480.tex` as the main file and compile with XeLaTeX. No Python step is needed to typeset the existing report.

## Figure sources

| Figure | Files |
|---|---|
| 1–2 · Cross-study results | Both earlier `results_secondary.csv` files and RFQ480 `scores.csv` |
| 3 · Day-by-day ranking | `trace_predictions.csv`, with the plotted values in `daily.csv` and fixed-prediction sensitivity in `leave_one_day_out.csv` |
| 4 · Measurement uncertainty | `ideal_approx.npy`, `standard_errors.npy`, `fidelity.csv` |
| 5 · Sampling trials | `diagnostic_trials.csv`, `diagnostic_centering.csv` |
| 6 · Job signatures | `diagnostic_job_identification.csv`, `events.csv`, `pqfm.npy` |
| 7 · Null replay | Both earlier `results_purged.csv` files |
| 8 · Job timeline | `jobs.csv`, `verification.csv` and each job's IBM metrics |

The log excerpts preserve the order of the original [execution log](../../experiments/rfq480/execution.log) and [analysis log](../../experiments/rfq480/analysis.log) with text wrapped for print. Full-precision timestamps, circuit files, IBM readbacks and measurement arrays are in [the experiment directory](../../experiments/rfq480).
