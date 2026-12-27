"""Build and execute a post-run diagnostic notebook. No IBM connection."""
from rfq480_review_notebooks import execute,md,code

execute('04_Diagnosis',[
md("""# Why did the measured features perform worse?

These are exploratory checks after the main backtest. The original predictions are read from disk. The experiments below use the same 480 synthetic requests and do not contact IBM. Row 0 in the matrices is the earliest selected request. The first forecast is at row 190."""),
code("""
    from pathlib import Path
    import os
    for var in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
        os.environ[var]='1'
    import numpy as np
    import pandas as pd
    from sklearn.metrics import roc_auc_score as auc
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from IPython.display import display
    root=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'experiments/rfq480/pqfm.npy').exists())
    out=root/'experiments/rfq480'
    t=pd.read_csv(out/'trace_predictions.csv')
    X=pd.read_csv(out/'X.csv')
    H=np.load(out/'pqfm.npy')
    E=np.load(out/'ideal_approx.npy').reshape(480,-1)
    S=np.load(out/'standard_errors.npy')
    y=t.y.values
    b=t.batch.values
    assert E.shape==H.shape==S.shape==(480,387)
    assert (t.event==np.arange(480)).all()
    scored=t.dropna()
    assert np.array_equal(scored.index,np.arange(190,480))
    names=['classical','simulation','hardware','combined']
    print('Test events',len(scored))
    display(pd.DataFrame([{'day':k,'rows':len(g),**{n:auc(g.y,g[n]) for n in names}}
                         for k,g in list(scored.groupby('day'))+[('pooled',scored)]]).round(4))
"""),
md("""## 1. The comparison that matters is across requests

For each column, calculate the correlation of the hardware and reference estimates across 480 events. The pooled correlation mixes different axes and qubits with very different baselines. A device could return almost the same baseline for each request and still score highly on that pooled measure.

Compare each reference column's standard deviation across requests to its typical uncertainty on IBM (root mean square of the returned standard errors). This comparison measures the scale of the problem. It is not a bound on prediction accuracy from all 387 columns together."""),
code("""
    z=E-E.mean(0)
    h=H-H.mean(0)
    corr=(z*h).sum(0)/np.sqrt((z*z).sum(0)*(h*h).sum(0))
    reference_sd=E.std(0)
    uncertainty=np.sqrt(np.mean(S**2,axis=0))
    print('Pooled correlation',round(np.corrcoef(E.ravel(),H.ravel())[0,1],4))
    print('Median within-feature correlation',round(np.median(corr),4))
    print('Median slope of hardware on reference',round(np.median((z*h).sum(0)/(z*z).sum(0)),4))
    print('Median reference variation',round(np.median(reference_sd),5))
    print('Median RMS standard error',round(np.median(uncertainty),5))
    print('Features with RMS error above reference variation',int(sum(uncertainty>reference_sd)),'of',H.shape[1])
"""),
md("""## 2. Can we identify the originating job?

The classifier sees examples of each of the eight jobs during training. It predicts the job number on held-out requests, without seeing the outcome. All jobs contain 60 requests, so a uniform guess has 12.5% accuracy. The last column describes how much of the total column-centered variation is due to differences in job means. This fraction is descriptive and depends on the column scales.

Identifying the job does not prove label leakage. We did not repeat the same requests in multiple batches or run a null control in this extension."""),
code("""
    cv=StratifiedKFold(5,shuffle=True,random_state=11)
    def lr(C):
        return make_pipeline(StandardScaler(),LogisticRegression(C=C,max_iter=1000))
    stats=[]
    for name,A in [('classical',X.values),('simulation',E),('hardware',H)]:
        acc=cross_val_score(lr(.1),A,b,cv=cv)
        centered=A-A.mean(0)
        byjob=np.stack([centered[b==j].mean(0) for j in range(1,9)])
        stats.append(dict(input=name,job_accuracy=acc.mean(),between_job_fraction=np.mean(byjob**2)/np.mean(centered**2)))
    pd.DataFrame(stats).to_csv(out/'diagnostic_job_identification.csv',index=False)
    display(pd.DataFrame(stats).round(4))
"""),
md("""## 3. What happens if we change one condition?

For this sensitivity check, keep a single logistic regression and regularization strength fixed. This makes the inputs the main change. The original study selected between models for each window. These diagnostic AUCs are separate from the published-style backtest above.

First simulate finite measurement counts by drawing independent plus/minus outcomes with probabilities from the approximate ideal circuit. This simplified model excludes gate errors, drift, readout mitigation and correlations between observables. It is a scale check, not a reconstruction of IBM's noise.

Then remove a mean offset for each job. Estimate each offset from the 173 training rows only and apply the same offset to that job's held-out rows. This can also remove genuine data differences by chance. It is not equivalent to a job-purged test."""),
code("""
    windows=pd.read_csv(out/'pred_hardware_0.csv').groupby('block_start',sort=True)
    def roll(A,center=False):
        pred=np.full(len(A),np.nan)
        for start,g in windows:
            train=np.arange(int(g.train_start.iloc[0]),int(g.train_end_exclusive.iloc[0]))
            test=g.i.values
            assert len(train)==173 and train.max()<test.min()
            F=A
            if center:
                offsets=np.stack([A[train[b[train]==j]].mean(0) for j in range(1,9)])
                F=A-offsets[b-1]
            pred[test]=lr(.01).fit(F[train],y[train]).predict_proba(F[test])[:,1]
        return auc(y[190:],pred[190:])
    checks=[]
    for name,A in [('classical',X.values),('simulation',E),('hardware',H),('combined',np.column_stack([X.values,H]))]:
        checks.append(dict(input=name,unaltered=roll(A),job_means_removed=roll(A,True)))
    pd.DataFrame(checks).to_csv(out/'diagnostic_centering.csv',index=False)
    display(pd.DataFrame(checks).round(4))
    rng=np.random.default_rng(42)
    def sampling_trials(shots):
        return np.array([roll(2*rng.binomial(shots,(1+E)/2)/shots-1) for _ in range(30)])
    rows=[]
    trials={}
    for shots in [1024,4096]:
        a=sampling_trials(shots)
        trials[str(shots)]=a
        rows.append(dict(shots=shots,mean_auc=a.mean(),trial_sd=a.std(ddof=1),minimum=a.min(),maximum=a.max()))
    pd.DataFrame(trials).to_csv(out/'diagnostic_trials.csv',index=False)
    pd.DataFrame(rows).to_csv(out/'diagnostic_sampling.csv',index=False)
    display(pd.DataFrame(rows).round(4))
"""),
md("""## 4. How did the original model selection change?

Adding 387 columns to the 84 originals gives 471 inputs for 173 training rows. A larger model can learn incidental patterns, and model selection can also change. Inspect how many blocks each method won on training cross-validation. The small number of test days and the lack of replicate jobs limit causal interpretation."""),
code("""
    counts={}
    for n in names:
        p=pd.read_csv(out/f'pred_{n}_0.csv').drop_duplicates('block_start')
        counts[n]=p.model.value_counts()
    display(pd.DataFrame(counts).fillna(0).astype(int))
""")])
