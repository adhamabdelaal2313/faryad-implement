"""Offline validation and analysis of the eight data-only IBM jobs."""
import os
for var in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[var]='1'
from rfq480 import OUT,ROOT,UP,KEYS,LABELS,selection,prepare,read,save,digest,now,np,pd
from hsbcrep import backtest as BT
from sklearn.metrics import roc_auc_score
import hashlib,sys
from pathlib import Path

def note(s):
    with (OUT/'analysis.log').open('a',encoding='utf8') as f: print(now(),s,file=f)
    print(s,flush=True)

def assemble():
    prepare()
    e,X,J,_,_=selection()
    circuit=read(OUT/'circuit.json')
    assert digest(OUT/'transpiled.qpy')==circuit['transpiled_sha256']
    cols=circuit['columns']
    records=[]
    H=np.full((480,3,129),np.nan)
    S=H.copy()
    for i in range(1,9):
        d=OUT/f'job{i}'
        rec=read(d/'record.json')
        assert rec['status']=='verified' and rec['batch']==i and rec['key']==KEYS[i-1]
        assert rec['backend']=='ibm_fez'
        sub=e[e.batch==i].sort_values('job_row')
        pd.testing.assert_frame_equal(sub.reset_index(drop=True),pd.read_csv(d/'rows.csv'))
        assert sub.job_row.tolist()==list(range(60))
        assert digest(d/'submitted.npy')==rec['input_sha256']
        np.testing.assert_array_equal(np.load(d/'submitted.npy'),J[sub.event][:,cols])
        for A,fn,h in [(H,'evs.npy','ev_sha256'),(S,'std.npy','sd_sha256')]:
            assert digest(d/fn)==rec[h]
            assert np.isnan(A[sub.event]).all()
            A[sub.event]=np.load(d/fn)
        met=read(d/'metrics.json')
        assert met['usage']['qpu_charge_time_seconds']==rec['seconds']
        assert rec['timestamps']==met['timestamps']
        records.append(dict(batch=i,job_id=rec['id'],key=rec['key'],backend=rec['backend'],
                     rows=len(sub),submitted_utc=rec['submitted'],**met['timestamps'],
                     collected_utc=rec['collected'],qpu_seconds=rec['seconds'],
                     before_s=rec['before']['usage_remaining_seconds'],after_s=rec['after']['usage_remaining_seconds'],
                     calibration=rec['calibration']))
    assert np.isfinite(H).all() and np.isfinite(S).all() and (S>=0).all()
    ledger=pd.DataFrame(records)
    assert ledger.job_id.nunique()==8
    ledger.to_csv(OUT/'jobs.csv',index=False)
    trace=e.merge(ledger[['batch','job_id']],on='batch',validate='many_to_one')
    assert trace.event.tolist()==list(range(480))
    trace.to_csv(OUT/'trace.csv',index=False)
    for M,name in [(H,'pqfm'),(S,'standard_errors')]:
        np.save(OUT/(name+'.npy'),M.reshape(480,-1))
        frame=pd.DataFrame(M.reshape(480,-1),columns=LABELS)
        frame.to_csv(OUT/(name+'.csv'),index=False)
        np.testing.assert_array_equal(pd.read_csv(OUT/(name+'.csv'),float_precision='round_trip').values,M.reshape(480,-1))
    return trace,ledger,H.reshape(480,-1),S.reshape(480,-1)

def fidelity(H,E):
    hc,ec=H-H.mean(0),E-E.mean(0)
    total=(hc*ec).sum(0)
    corr=total/np.sqrt((hc*hc).sum(0)*(ec*ec).sum(0))
    slope=total/(ec*ec).sum(0)
    f=pd.DataFrame(dict(feature=LABELS,axis=[x[0] for x in LABELS],
         logical_qubit=[int(x[1:]) for x in LABELS],physical_qubit=read(OUT/'design.json')['chain']*3,
         correlation=corr,slope=slope,mean_absolute_error=np.mean(abs(E-H),axis=0)))
    f.to_csv(OUT/'fidelity.csv',index=False)
    return f

def evaluate(name,A,e,blind=0):
    # Same train fraction, block fraction, grids and seed as the H5 primary analysis.
    assert BT.HAVE_XGB
    nt,block=round(0.36*len(e)),max(8,round(0.04*len(e)))
    fam={k:BT.families()[k] for k in ('LR','XGB')}
    note(f'Fitting {name}, gap {blind} days, training {nt}, blocks {block}.')
    p=BT.rolling(A,e.y.values,e.time_ms.values,e.day.values,n_train=nt,block=block,blind_days=blind,fams=fam,seed=0)
    p['source_index']=e.source_index.values[p.i]
    p['block_start']=p.i//block*block
    p['train_end_exclusive']=[int(b) if not blind else np.searchsorted(e.time_ms.values,e.time_ms.iloc[b]-blind*86400000) for b in p.block_start]
    p['train_start']=p.train_end_exclusive-nt
    p.to_csv(OUT/f'pred_{name}_{blind}.csv',index=False)
    note(f'{name}, {blind} days, {BT.summarize(p)}')
    return p

def reference():
    prepare()
    e,X,*_=selection()
    E=np.load(OUT/'ideal_approx.npy').reshape(len(e),-1)
    assert read(OUT/'simulation.json')['J_sha256']==digest(OUT/'J.npy')
    for name,A in [('classical',X.values),('simulation',E)]:
        for blind in (0,1,2):
            evaluate(name,A,e,blind)

def hardware():
    e,ledger,H,S=assemble()
    E=np.load(OUT/'ideal_approx.npy').reshape(len(e),-1)
    f=fidelity(H,E)
    note(f'Median feature correlation {f.correlation.median():.5f}')
    for blind in (0,1,2):
        evaluate('hardware',H,e,blind)
    evaluate('combined',np.column_stack([selection()[1].values,H]),e)

def comparison():
    rows=[]
    for b in (0,1,2):
        ref=pd.read_csv(OUT/f'pred_classical_{b}.csv')
        for name in ['classical','simulation','hardware']+(['combined'] if b==0 else []):
            p=pd.read_csv(OUT/f'pred_{name}_{b}.csv')
            pd.testing.assert_frame_equal(ref[['i','source_index','y']],p[['i','source_index','y']])
            rows.append(dict(input=name,gap_days=b,**BT.summarize(p),
                       difference_vs_classical=roc_auc_score(p.y,p.p)-roc_auc_score(ref.y,ref.p)))
    s=pd.DataFrame(rows)
    s.to_csv(OUT/'scores.csv',index=False)
    return s

if __name__=='__main__':
    if 'reference' in sys.argv: reference()
    if 'hardware' in sys.argv: hardware()
    if 'compare' in sys.argv: print(comparison())
