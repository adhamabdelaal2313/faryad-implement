"""Render offline, executed verification and H5 notebooks from the saved IBM results."""
from pathlib import Path
import nbformat as nb
from nbclient import NotebookClient
from textwrap import dedent
import sys
from rfq480 import ROOT,OUT
N=nb.v4
def md(s): return N.new_markdown_cell(dedent(s).strip())
def code(s): return N.new_code_cell(dedent(s).strip())
def intro():
    return code("""
    from pathlib import Path
    import sys
    root = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p/'scripts/rfq480.py').exists())
    sys.path.insert(0,str(root/'scripts'))
    from rfq480 import OUT, read, digest, selection, prepare, np, pd, LABELS
    from rfq480_analysis import assemble, fidelity, comparison, evaluate, BT
    from IPython.display import display
    prepare()
    events, X, J, mu, sigma = selection()
    """)
def execute(name,cells):
    book=N.new_notebook(cells=cells)
    NotebookClient(book,kernel_name='python3',timeout=3600,resources={'metadata':{'path':str(ROOT)}}).execute()
    nb.write(book,ROOT/'notebooks'/('RFQ480_'+name+'.ipynb'))
    print(name,'complete',flush=True)

def review():
    execute('02_Verification',[
    md("""# From an RFQ to its IBM measurements

    An RFQ is a request for a price. This run used 480 simulated requests. For each request the circuit takes 84 inputs, then IBM estimates X, Y and Z for each of 129 qubits. Those 387 numbers are the projected quantum feature map (PQFM) for that request.

    This notebook works offline. The file ibm_native.npz in each batch contains the two arrays retrieved again through IBM Runtime. They are estimates and standard errors, not individual shot bitstrings. The separate readback script uses IBM job IDs to fetch them without submitting work."""),
    intro(),
    md("""## 1. Check what IBM received

    The following test compares the circuits saved by IBM with the submitted circuit. It checks each input parameter, the physical qubit behind every measurement and the order of the returned numbers. It also compares every measurement and standard error from the second download with the first. A mismatch stops this notebook."""),
    code("""
    from rfq480_verify import verify_one
    verified=pd.DataFrame([verify_one(i) for i in range(1,9)])
    verified.to_csv(OUT/'verification.csv',index=False)
    display(verified.drop(columns=['calibration','retrieved_utc']))
    print('Total parameter values checked',verified.inputs_checked.sum())
    print('Total measurements checked',verified.values_checked.sum())
    print('Total standard errors checked',verified.errors_checked.sum())
    """),
    md("""## 2. Time and billing

    Batch numbers describe data assignment. IBM job IDs show the actual order of submission when sorted by creation time. Billing covers the time IBM charged to each account. Waiting in the queue, fetching results and analysis take additional time. The timestamps below come from IBM in UTC."""),
    code("""
    trace, jobs, H, S = assemble()
    display(jobs.sort_values('created')[['batch','key','job_id','created','running','finished','qpu_seconds']])
    by_key=jobs.sort_values('created').groupby('key').agg(jobs=('job_id','size'),before=('before_s','first'),billed=('qpu_seconds','sum'),remaining=('after_s','last'))
    display(by_key)
    print('Billed seconds',by_key.billed.sum(),'   Remaining at last collection',by_key.remaining.sum())
    print('Feature matrix',H.shape, '    Standard errors',S.shape)
    """),
    md("""## 3. Follow one request

    Change event below to any integer from 0 through 479. The event is the chronological position in this experiment. The source index is the zero-based row of the original CSV, and csv_line counts the header as line 1. A job row is the position in the submitted batch, starting at zero. The target y stays on the local computer."""),
    code("""
    event=0
    row=trace.iloc[event]
    d=OUT/f'job{row.batch}'
    print(row.to_string())
    V=np.load(d/'ibm_bindings.npy')
    order=read(OUT/'circuit.json')['columns']
    expected=2*np.pi*np.tanh((X.iloc[event].values-mu)/np.where(sigma>0,sigma,1)/3)
    np.testing.assert_allclose(V[row.job_row],expected[order],atol=1e-13)
    params=pd.DataFrame({'feature':X.columns[order], 'original':X.iloc[event].values[order],
                         'scaled':expected[order], 'IBM input':V[row.job_row]})
    display(params.head(12))
    print('All 84 values match.')
    """),
    md("""The gate list in gates.csv maps features to rotations. A single input can affect many measurements. The values below are three different measurements of each qubit, with a separate uncertainty estimate for each."""),
    code("""
    raw=np.load(d/'ibm_native.npz')
    np.testing.assert_array_equal(raw['evs'][:,row.job_row],H[event])
    np.testing.assert_array_equal(raw['stds'][:,row.job_row],S[event])
    view=pd.DataFrame({'feature':LABELS,'physical qubit':read(OUT/'design.json')['chain']*3,
                       'IBM estimate':H[event],'standard error':S[event]})
    display(view.iloc[[q+offset for q in (0,64,128) for offset in (0,129,258)]])
    print('The complete row matches all 387 estimates and all 387 errors.')
    """),
    md("""## 4. Check against the ideal circuit

    The reference comes from Faryad's Pauli propagation method without device noise. To limit CPU cost the calculation drops small terms. For two requests we also calculated all 387 ideal measurements using the exact light-cone method. This checks the approximation on those two rows only.

    For each measurement we compare how it changes across 480 requests on the hardware and in the reference. A correlation near one indicates a similar pattern of changes. Pooling all measurements into one number can look much better because the qubits have different baseline values."""),
    code("""
    sim=read(OUT/'simulation.json')
    assert sim['J_sha256']==digest(OUT/'J.npy')
    E=np.load(OUT/'ideal_approx.npy').reshape(480,-1)
    exact=np.load(OUT/'exact_check.npy').reshape(2,-1)
    print('Checked events',sim['events'],'    Maximum absolute approximation error',abs(E[sim['events']]-exact).max())
    f=fidelity(H,E)
    display(f.groupby('axis')[['correlation','slope','mean_absolute_error']].median().round(4))
    print('Median correlation across 387 features',round(f.correlation.median(),4))
    print('Correlation pooling all entries',round(np.corrcoef(H.ravel(),E.ravel())[0,1],4))
    """),
    md("""## 5. Execution history

    One failed submission to batch 7 returned no ID. The IBM account history, tag search and unchanged balance were checked before retrying. Entries about AccountNotFoundError concern the separate verification script, which initially counted blank lines when selecting an account. The live launcher already skipped blank lines. The checks above use the successful downloads."""),
    code("""print((OUT/'execution.log').read_text(encoding='utf8'))""")])

def results():
    execute('03_Backtest',[
    md("""# Synthetic RFQ backtest

    We use the primary rolling comparison from Faryad’s H5 notebook on our own synthetic requests. Hardware features come from eight IBM jobs. The computer fits the predictors after the hardware measurements have been collected.

    The purpose is to see whether the measured features rank filled requests above unfilled requests. An AUC of 0.5 means chance ranking. Higher is better. This run used randomized job assignment only. It cannot reproduce the chronological or zero-input control comparisons."""),
    intro(),
    md("""## Recreate the input sets

    The original inputs, the approximate ideal circuit and the measured circuit all refer to the same events. The combined model receives both original and hardware columns. Full-file scaling matches the earlier synthetic experiment and uses future input distributions. This is a retrospective comparison."""),
    code("""
    trace,jobs,H,S=assemble()
    E=np.load(OUT/'ideal_approx.npy').reshape(480,-1)
    A={'classical':X.values,'simulation':E,'hardware':H,'combined':np.column_stack([X.values,H])}
    for name,a in A.items(): print(name,a.shape)
    print('Faryad backtest module',Path(BT.__file__).name)
    print('Training rows',round(.36*len(trace)),'   Block size',round(.04*len(trace)))
    """),
    md("""## Rolling predictions

    At each step the model uses the latest 173 eligible earlier events. It predicts the next block of up to 19 events. Faryad’s code chooses between logistic regression and XGBoost by three-fold cross-validation inside each training window. A gap of one or two days excludes the most recent history before training and reduces the number of eligible test rows.

    The saved predictions were generated with rfq480_analysis.py. Set refit to True to repeat the fits locally. No IBM access is needed. Each row is checked against the original outcome and the training window used for that prediction."""),
    code("""
    refit=False
    for gap in (0,1,2):
        for name,a in A.items():
            if gap and name=='combined': continue
            if refit: evaluate(name,a,trace,gap)
            p=pd.read_csv(OUT/f'pred_{name}_{gap}.csv')
            np.testing.assert_array_equal(p.y,trace.y.values[p.i])
            np.testing.assert_array_equal(p.source_index,trace.source_index.values[p.i])
            assert (p.train_end_exclusive-p.train_start==173).all()
            assert (p.train_end_exclusive<=p.block_start).all() and (p.train_start>=0).all()
            if gap:
                assert (trace.time_ms.values[p.train_end_exclusive-1] < trace.time_ms.values[p.block_start]-gap*86400000).all()
    scores=comparison()
    display(scores[['gap_days','input','n','pooled_auc','median_day_auc','difference_vs_classical']].round(4))
    """),
    md("""## Trace one prediction

    The first 190 events have no zero-gap test prediction because the first complete block with enough training data begins at event 190. The remaining 290 are predicted in order. The source index and job row link each prediction back to the input table and IBM result."""),
    code("""
    linked=trace.copy()
    for name in A:
        pred=pd.read_csv(OUT/f'pred_{name}_0.csv').set_index('i')
        linked[name]=linked.event.map(pred.p)
    linked.to_csv(OUT/'trace_predictions.csv',index=False)
    print(linked.dropna().iloc[0].to_string())
    auc=scores[scores.gap_days==0].set_index('input').pooled_auc
    print('Hardware minus original input AUC',round(auc.hardware-auc.classical,4))
    print('Combined minus original input AUC',round(auc.combined-auc.classical,4))
    """),
    md("""Each comparison within a gap uses identical test rows. Different gaps have different test populations. A difference in AUC on this sample does not establish an advantage or identify its cause. The 320-event audit used other requests and included control jobs. Those results are kept separate.""")])

if __name__=='__main__':
    if 'review' in sys.argv: review()
    if 'results' in sys.argv: results()
