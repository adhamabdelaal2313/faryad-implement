"""Read already-completed jobs back from IBM. This script cannot submit jobs."""
import logging,sys,time
logging.disable(logging.WARNING)
from qiskit import qpy
from qiskit_ibm_runtime import QiskitRuntimeService
from rfq480 import ROOT,OUT,hw,read,save,digest,now,np,retry_read

def verify(i,services):
    d=OUT/f'job{i}'
    rec=read(d/'record.json')
    k=rec['key']
    if k not in services:
        token=[v.strip() for v in (ROOT/'api ibm.txt').read_text(encoding='utf-8-sig').splitlines() if v.strip()][k-1]
        services[k]=retry_read(lambda:QiskitRuntimeService(channel='ibm_quantum_platform',token=token))
    j=retry_read(lambda:services[k].job(rec['id']))
    assert j.job_id()==rec['id'] and j.backend().name=='ibm_fez'
    inputs=retry_read(lambda:j.inputs)
    (pub,)=inputs['pubs']
    qc,observables,V,precision=pub
    np.testing.assert_array_equal(V,np.load(d/'submitted.npy'))
    with (OUT/'transpiled.qpy').open('rb') as f: local=qpy.load(f)[0]
    print(i,'circuit equality',qc==local,'observable',str(observables[0])[:200],flush=True)
    assert len(observables)==387
    assert qc.count_ops()==local.count_ops()
    assert [p.name for p in qc.parameters]==[p.name for p in local.parameters]
    with (d/'ibm_circuit.qpy').open('wb') as f: qpy.dump(qc,f)
    np.save(d/'ibm_bindings.npy',V)
    save(d/'ibm_observables.json',observables)
    save(d/'ibm_options.json',inputs['options'])
    result=retry_read(j.result)
    (ev,sd),=hw.unpack(result,[129])
    np.testing.assert_array_equal(ev,np.load(d/'evs.npy'))
    np.testing.assert_array_equal(sd,np.load(d/'std.npy'))
    np.savez_compressed(d/'ibm_native.npz',evs=result[0].data.evs,stds=result[0].data.stds)
    props=retry_read(j.properties)
    if props: save(d/'ibm_properties.json',props.to_dict())
    save(d/'readback.json',dict(job_id=j.job_id(),backend=j.backend().name,checked=now(),inputs_equal=True,
               circuit_equal=bool(qc==local),observable_count=len(observables),expectations_equal=True,
               errors_equal=True,job_calibration=str(props.last_update_date) if props else None,
               native_shape=list(result[0].data.evs.shape),tags=j.tags))
    print(now(),i,'checked',flush=True)

if __name__=='__main__':
    services={}
    waiting=set(range(1,9))
    start=time.monotonic()
    while waiting:
        for i in sorted(waiting):
            d=OUT/f'job{i}'
            if (d/'readback.json').exists():
                waiting.remove(i)
            elif (d/'record.json').exists() and read(d/'record.json')['status']=='verified':
                try: verify(i,services)
                except Exception as exc:
                    import traceback
                    print(i,type(exc).__name__,traceback.extract_tb(exc.__traceback__)[-1].lineno,flush=True)
                    sys.exit(1)
                waiting.remove(i)
        if '--wait' not in sys.argv or time.monotonic()-start>3600: break
        if waiting: time.sleep(12)
