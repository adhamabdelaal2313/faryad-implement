"""Generate RFQ quantum features. A normal notebook replay is offline."""
from pathlib import Path
from datetime import datetime,timezone
import sys, os, time, hashlib, json, platform
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
UP=ROOT/'vendor/hardware-qml-audit'
sys.path.insert(0,str(UP))
from hsbcrep import pqfm,cryptofill,hardware as hw
OLD=ROOT/'experiments/synthetic_ibm_fez'
OUT=ROOT/'experiments/rfq480'
CSV=ROOT/'data/fgp_regime_c_faryad_ready.csv'
PILOT=OLD/'pilot/pilot_proof.json'
KEYS=[1,3,2,1,3,2,1,3]
LABELS=[f'{p}{q:03d}' for p in 'XYZ' for q in range(129)]

def now(): return datetime.now(timezone.utc).isoformat(timespec='seconds')
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text(encoding='utf8'))
def save(p,d):
    temp=p.with_suffix(p.suffix+'.tmp')
    temp.write_text(json.dumps(d,indent=2,default=str),encoding='utf8')
    temp.replace(p)

def log(s):
    line=now()+'  '+s
    print(line,flush=True)
    with (OUT/'execution.log').open('a',encoding='utf8') as f: print(line,file=f)

def prior_info():
    if PILOT.exists(): return read(PILOT)
    return read(OUT/'prior_subset.json')

def selection():
    df=pd.read_csv(CSV)
    X=df.drop(columns=['t','day','y'])
    J,mu,sd=cryptofill.hsbc_scale(X.values)
    prev=np.load(OLD/'cohort_orig_idx.npy')
    np.testing.assert_allclose(J[prev],np.load(OLD/'J_320.npy'),rtol=0,atol=1e-12)
    exclude=np.union1d(prev,prior_info()['pilot_events'])
    rng=np.random.default_rng(20261226)
    src=np.concatenate([rng.choice(np.setdiff1d(np.flatnonzero(df.day==d),exclude),60,replace=False) for d in range(8)])
    src=src[np.argsort(df.t.values[src],kind='stable')]
    assert len(np.unique(src))==480 and not np.intersect1d(src,exclude).size
    assert J.shape==(4136,84) and np.isfinite(J).all()
    e=df.iloc[src][['day','t','y']].reset_index(drop=True)
    e.insert(0,'source_index',src)
    e.insert(0,'event',np.arange(480))
    e['time_ms']=np.rint(e.t*86400000).astype('int64')
    e['csv_line']=src+2
    slots=np.argsort(np.random.default_rng(11).permutation(480))
    e['batch']=1+slots%8
    e['job_row']=slots//8
    e['key_number']=np.array(KEYS)[slots%8]
    return e,X.iloc[src].reset_index(drop=True),J[src],mu,sd

def prepare():
    e,X,J,mu,sd=selection()
    design=read(OUT/'design.json')
    for path,h in design['files'].items():
        if ROOT/path==PILOT and not PILOT.exists():
            # In the shareable copy only the exclusion list and qubit chain are provided.
            assert prior_info()['source_sha256']==h
            continue
        # The original Windows run used a mixture of LF and CRLF. Permit only
        # line-ending conversion for tracked text, never for binary evidence.
        source=ROOT/path
        if digest(source)!=h:
            assert source.suffix in ('.csv','.py','.json'),path
            lf=source.read_bytes().replace(b'\r\n',b'\n')
            assert h in {hashlib.sha256(v).hexdigest() for v in (lf,lf.replace(b'\n',b'\r\n'))},path
    assert design['keys']==KEYS and design['features']==list(X) and design['chain']==prior_info()['chain']
    np.testing.assert_array_equal(J,np.load(OUT/'J.npy'))
    pd.testing.assert_frame_equal(e,pd.read_csv(OUT/'events.csv'))
    pd.testing.assert_frame_equal(X,pd.read_csv(OUT/'X.csv'))
    np.testing.assert_allclose(J,pd.read_csv(OUT/'angles.csv').values,atol=1e-14,rtol=1e-14)

def retry_read(fn):
    for n in range(8):
        try: return fn()
        except Exception as exc:
            log(f'Read failed ({type(exc).__name__}, cause {type(exc.__cause__).__name__}), attempt {n+1} of 8.')
            if n==7: raise RuntimeError('IBM read failed') from None
            time.sleep(min(20,4*(n+1)))

def balance(s):
    u=retry_read(s.usage)
    assert u['usage_limit_seconds']==600
    return {k:v for k,v in u.items() if k.endswith('_seconds') and isinstance(v,(int,float))}

class Live:
    def connect(self,key):
        if key in self.s: return
        from qiskit_ibm_runtime import QiskitRuntimeService
        tokens=[x.strip() for x in (ROOT/'api ibm.txt').read_text(encoding='utf-8-sig').splitlines() if x.strip()]
        log(f'Checking key {key} for access and available time.')
        s=retry_read(lambda:QiskitRuntimeService(channel='ibm_quantum_platform',token=tokens[key-1]))
        assert len(s.instances())==1 and s.instances()[0]['plan']=='open'
        assert all(other.active_instance()!=s.active_instance() for other in self.s.values())
        b=retry_read(lambda:s.backend('ibm_fez'))
        st=retry_read(b.status)
        assert st.operational
        log(f'Key {key}, ibm_fez operational, {st.pending_jobs} pending, {balance(s)["usage_remaining_seconds"]} seconds available.')
        self.s[key],self.b[key]=s,b

    def __init__(self):
        import qiskit,qiskit_ibm_runtime
        from qiskit import qpy
        prepare()
        self.events=pd.read_csv(OUT/'events.csv')
        self.J=np.load(OUT/'J.npy')
        self.s,self.b={},{}
        self.connect(1)
        ops=pqfm.pqfm(129,84,'longer')
        chain=read(OUT/'design.json')['chain']
        isa,cols,self.obs=hw.build_isa(129,ops,84,chain,self.b[1],seed=0)
        assert sorted(cols)==list(range(84)) and hw.two_q_count(isa)==(3072,48)
        self.cols=cols
        if not (OUT/'circuit.json').exists():
            for name,circuit in [('logical',pqfm.to_circuit(129,ops,84)[0]),('transpiled',isa)]:
                with (OUT/(name+'.qpy')).open('wb') as f: qpy.dump(circuit,f)
            save(OUT/'circuit.json',dict(python=platform.python_version(),qiskit=qiskit.__version__,
                runtime=qiskit_ibm_runtime.__version__,columns=cols,counts=dict(isa.count_ops()),
                two_qubit_depth=48,depth=isa.depth(),seed=0,trex=True,pauli_twirling=True,zne=False,
                transpiled_sha256=digest(OUT/'transpiled.qpy')))
        info=read(OUT/'circuit.json')
        assert info['columns']==cols and digest(OUT/'transpiled.qpy')==info['transpiled_sha256']
        with (OUT/'transpiled.qpy').open('rb') as f: self.isa=qpy.load(f)[0]
        assert [p.index for p in self.isa.parameters]==cols
        log('Circuit ready. 129 qubits, 84 parameters, 3072 CZ gates, two-qubit depth 48, 387 observables.')

    def collect(self,i,job):
        d=OUT/f'job{i}'
        rec=read(d/'record.json')
        s=self.s[rec['key']]
        last=None
        while True:
            status=str(retry_read(job.status))
            if status!=last:
                log(f'Job {i} {job.job_id()} {status}')
                last=status
            if status=='DONE': break
            if status in ('CANCELLED','ERROR'):
                rec['status']=status
                save(d/'record.json',rec)
                raise RuntimeError(status)
            time.sleep(15)
        result=retry_read(job.result)
        (ev,sd),=hw.unpack(result,[129])
        np.save(d/'evs.npy',ev)
        np.save(d/'std.npy',sd)
        save(d/'metadata.json',{'result':result.metadata,'pub':result[0].metadata})
        metrics=retry_read(job.metrics)
        save(d/'metrics.json',metrics)
        rec.update(seconds=float(retry_read(job.usage)),after=balance(s),collected=now(),timestamps=metrics['timestamps'])
        assert ev.shape==sd.shape==(60,3,129) and np.isfinite(ev).all() and np.isfinite(sd).all() and sd.min()>=0
        assert rec['seconds']>0 and rec['seconds']==metrics['usage']['qpu_charge_time_seconds']
        rec.update(status='verified',ev_sha256=digest(d/'evs.npy'),sd_sha256=digest(d/'std.npy'))
        save(d/'record.json',rec)
        log(f'Job {i} verified, {rec["seconds"]} seconds charged. Key {rec["key"]} has {rec["after"]["usage_remaining_seconds"]} seconds left.')

    def batch(self,indices):
        if os.environ.get('RFQ480_LIVE')!='yes' or not __debug__: raise RuntimeError('Live submission disabled')
        pending=[]
        for i in indices:
            assert 1<=i<=8
            key=KEYS[i-1]
            d=OUT/f'job{i}'
            d.mkdir(exist_ok=True)
            if (d/'record.json').exists():
                rec=read(d/'record.json')
                if rec.get('status')=='verified': continue
                if 'id' not in rec: raise RuntimeError('Uncertain submission. Reconcile IBM history first.')
                self.connect(key)
                pending.append((i,retry_read(lambda:self.s[key].job(rec['id']))))
                continue
            self.connect(key)
            s,b=self.s[key],self.b[key]
            done=[read(p) for p in OUT.glob('job*/record.json')]
            if i!=1: assert read(OUT/'job1/record.json')['status']=='verified'
            assert not any(r['key']==key and r['status']!='verified' for r in done)
            estimate=max([66]+[r.get('seconds',0) for r in done])
            before=balance(s)
            assert before['usage_remaining_seconds']>=estimate+8 and retry_read(b.status).operational
            assert sum(r.get('seconds',estimate) for r in done)+estimate+8<=711
            rows=self.events.query('batch==@i').sort_values('job_row')
            V=self.J[rows.event][:,self.cols].copy()
            assert V.shape==(60,84) and np.isfinite(V).all()
            np.save(d/'submitted.npy',V)
            rows.to_csv(d/'rows.csv',index=False)
            props=retry_read(lambda:b.properties(refresh=True))
            save(d/'calibration.json',props.to_dict())
            est=hw.make_estimator(b,1024,hardware=True)
            est.options.environment.job_tags=[f'rfq480-data-{i}']
            rec=dict(batch=i,key=key,backend=b.name,before=before,submitted=now(),status='submitting',
                     calibration=str(props.last_update_date),input_sha256=digest(d/'submitted.npy'))
            with (d/'record.json').open('x') as f: json.dump(rec,f,indent=2)
            log(f'Sending job {i} on key {key}. Only 60 sets of 84 scaled inputs, no targets.')
            job=est.run([(self.isa,self.obs,V)])
            rec.update(id=job.job_id(),status='submitted')
            save(d/'record.json',rec)
            log(f'Job {i} accepted as {rec["id"]}')
            pending.append((i,job))
        for i,job in pending: self.collect(i,job)
