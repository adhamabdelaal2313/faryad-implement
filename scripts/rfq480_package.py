"""Assemble a portable review package. Uses only a fixed list of experiment paths."""
import sys,hashlib,zipfile,subprocess,tempfile
from importlib.metadata import version
from rfq480 import OUT,ROOT,UP,PILOT,read,save,digest,prepare,pd,np
from pathlib import Path

def package():
    prepare()
    prior=read(PILOT)
    save(OUT/'prior_subset.json',dict(source_sha256=digest(PILOT),pilot_events=prior['pilot_events'],chain=prior['chain']))
    jobs=pd.read_csv(OUT/'jobs.csv').sort_values('created')
    v=pd.read_csv(OUT/'verification.csv')
    t=pd.read_csv(OUT/'trace_predictions.csv')
    s=pd.read_csv(OUT/'scores.csv')
    f=pd.read_csv(OUT/'fidelity.csv')
    assert len(v)==8 and len(t)==480 and len(f)==387 and len(s)==10
    bill=jobs.groupby('key').agg(start_s=('before_s','first'),jobs=('job_id','size'),charged_s=('qpu_seconds','sum'),left_s=('after_s','last'))
    assert (bill.start_s-bill.charged_s==bill.left_s).all()
    bill.to_csv(OUT/'billing.csv')
    money=int(bill.charged_s.sum())
    left=int(bill.left_s.sum())
    example=t.dropna().iloc[0]
    event=int(example.event)
    h=np.load(OUT/'pqfm.npy')
    err=np.load(OUT/'standard_errors.npy')
    y=s[s.gap_days==0].set_index('input').pooled_auc
    elapsed=(pd.to_datetime(jobs.finished,utc=True).max()-pd.to_datetime(jobs.created,utc=True).min()).total_seconds()
    ledger=jobs[['batch','key','job_id','qpu_seconds','after_s']].to_string(index=False)
    report=f"""# Synthetic RFQs on IBM Fez

Open **docs/rfq480/RFQ480_IEEE.pdf** for the IEEE conference paper and **docs/rfq480/RFQ480.pdf** for the detailed supplement and logs. Both LaTeX sources and all vector figures are in the same directory.

Eight IBM Estimator jobs produced 387 projection values per request for 480 synthetic requests for quote (RFQs). Each job contains 60 requests. This extension uses a random assignment to jobs. The 320 requests and pilot rows in the previous experiment were excluded. There are no zero-input or chronological controls here.

The 480 × 387 file **pqfm.csv** contains only measurements. The row number is the event number, starting at zero. Every column has a matching uncertainty in **standard_errors.csv**. The two .npy matrices store the same data. The 387 columns are X000 to X128, Y000 to Y128, then Z000 to Z128. IBM returned expectation values and standard errors. There are no individual shot bitstrings in this Estimator output.

## Check one example

Event {event} comes from line {int(example.csv_line)} of the synthetic CSV, counting the header as line 1. It went to job {example.job_id}, batch {int(example.batch)}, row {int(example.job_row)} in that job (starting at zero). Its first measurement X000 was {h[event,0]:.8f} with standard error {err[event,0]:.8f}. The observed target was {int(example.y)} and the hardware-feature model gave {example.hardware:.6f} as the estimated probability of class 1.

To check another example, open notebook 02 and change the event number. Use **trace_predictions.csv** for the lookup from source line to job, row, label and zero-gap predictions. Blank predictions are expected in the initial training period.

## Billing

IBM charged {money} seconds ({money//60} min {money%60} s) in total. The last collected balances add to {left} seconds ({left//60} min {left%60} s). About {elapsed/60:.1f} minutes elapsed from the first job creation to the final completion, including queues and interruptions. All job timestamps in jobs.csv are in UTC. Calibration timestamps carry a local offset.

```
{ledger}

{bill.to_string()}
```

The initial account check timed out before any submission. The launcher was changed to connect to each account as needed. A later submission attempt for batch 7 failed without an ID. The IBM history and tag search showed no matching job, and usage had not changed. The unaccepted attempt was preserved. One successful job for that batch appears above. Separate verification queries initially mishandled blank lines between account entries. The reader was corrected and the verification repeated. The time-ordered record is execution.log. The hardware notebook was resumed and prints previously collected results for the early jobs.

## Results

Faryad's original projection circuit used here has 129 qubits, four steps and 1,536 data rotations. It compiled to 3,072 CZ gates at two-qubit depth 48. Each request supplies 84 scaled inputs without its outcome. The 1,024-shot setting, Pauli twirling and readout correction were checked in returned metadata.

The median correlation between measured and simulated values of the same feature across requests was {f.correlation.median():.4f}. This compares the signal from one request to the next. The simulation is a Pauli propagation approximation with a 1e-6 cutoff. Two rows were also evaluated by exact light-cone simulation. The largest discrepancy on those two rows was {float(read(OUT/'simulation.json')['max_error_checked']):.3g}. The simulated values are stored separately.

AUC measures how often the model ranks a positive outcome above a negative one, with half credit for ties. At zero gap the measured features scored {y.hardware:.4f}, versus {y.classical:.4f} from the original inputs. Combining both gave {y.combined:.4f}. These figures describe this sample. There is no claim of reproducing the Binance scores or establishing a quantum advantage.

```
{s[['input','gap_days','n','pooled_auc','difference_vs_classical']].round(4).to_string(index=False)}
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
"""
    report='\n'.join(l.rstrip() for l in report.splitlines())+'\n'
    (OUT/'README.md').write_text(report,encoding='utf8')
    modules=['numpy','pandas','scipy','scikit-learn','xgboost','networkx','qiskit','qiskit-ibm-runtime','nbformat','nbclient','ipykernel','jupyter','matplotlib']
    (OUT/'requirements-review.txt').write_text(''.join(f'{p}=={version(p)}\n' for p in modules),encoding='utf8')
    paths=[ROOT/p for p in read(OUT/'design.json')['files'] if ROOT/p!=PILOT]
    paths+=[UP/'LICENSE',UP/'README.md',UP/'CITATION.cff']
    paths+=[p for p in (ROOT/'docs/rfq480').rglob('*') if p.is_file() and p.suffix in {'.pdf','.tex','.png','.py','.txt','.csv','.md'}]
    for folder in ['binance_reproduction/outputs','synthetic_ibm_fez/results']:
        paths+=[ROOT/'experiments'/folder/name for name in ('results_secondary.csv','results_purged.csv','results_primary.csv','results_batchid.json')]
    paths+=[ROOT/'experiments/binance_reproduction/outputs/results_exploratory.json',ROOT/'experiments/synthetic_ibm_fez/results/fingerprints.json',ROOT/'experiments/synthetic_ibm_fez/results/results_arms_ci.csv']
    paths+=list((ROOT/'scripts').glob('rfq480*.py'))
    paths+=list((ROOT/'notebooks').glob('RFQ480_0*.ipynb'))
    paths+=[p for p in OUT.rglob('*') if p.is_file() and p.suffix not in ['.zip','.tmp']]
    assert len([p for p in paths if p.suffix=='.ipynb'])==4
    files={p.relative_to(ROOT).as_posix():p for p in paths}
    sensitive=[l.strip() for l in (ROOT/'api ibm.txt').read_bytes().splitlines() if l.strip()]+[b'crn:'+b'v1:']
    assert len(sensitive)==4
    bundle=ROOT/'RFQ480_review.zip'
    with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        manifest={}
        for name,p in sorted(files.items()):
            data=p.read_bytes()
            assert not any(s in data for s in sensitive),name
            assert data and 'partial.ipynb' not in name
            z.writestr(name,data)
            manifest[name]=hashlib.sha256(data).hexdigest()
        z.writestr('START_HERE.md',report.encode('utf8'))
        manifest['START_HERE.md']=hashlib.sha256(report.encode('utf8')).hexdigest()
        z.writestr('SHA256SUMS.txt',''.join(f'{h}  {n}\n' for n,h in manifest.items()))
    with zipfile.ZipFile(bundle) as z, tempfile.TemporaryDirectory() as folder:
        assert z.testzip() is None
        z.extractall(folder)
        subprocess.run([sys.executable,'scripts/rfq480_integrity.py'],cwd=folder,check=True)
        subprocess.run([sys.executable,'-c',"import sys;sys.path.insert(0,'scripts');from rfq480 import prepare;prepare()"],cwd=folder,check=True)
    print('Portable review passed',bundle.stat().st_size)
if __name__=='__main__': package()
