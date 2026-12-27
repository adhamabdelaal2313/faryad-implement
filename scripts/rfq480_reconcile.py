"""Look up one uncertain IBM submission by its unique tag. No new jobs."""
import sys,logging
from rfq480 import ROOT,OUT,read,save,log,retry_read,np,balance
from qiskit_ibm_runtime import QiskitRuntimeService
logging.disable(logging.WARNING)

def reconcile(i):
    d=OUT/f'job{i}'
    rec=read(d/'record.json')
    token=[v.strip() for v in (ROOT/'api ibm.txt').read_text(encoding='utf-8-sig').splitlines() if v.strip()][rec['key']-1]
    s=retry_read(lambda:QiskitRuntimeService(channel='ibm_quantum_platform',token=token))
    tag=f'rfq480-data-{i}'
    jobs=retry_read(lambda:s.jobs(limit=10))
    log(f'IBM reconciliation of job {i}. Remaining time {balance(s)["usage_remaining_seconds"]} s.')
    for j in jobs[:5]: print(j.job_id(),j.creation_date,j.status(),tag in (j.tags or []))
    matches=retry_read(lambda:s.jobs(job_tags=[tag],limit=10))
    log(f'IBM returned {len(matches)} jobs with tag {tag}.')
    if len(matches)==1:
        j=matches[0]
        inputs=retry_read(lambda:j.inputs)
        np.testing.assert_array_equal(inputs['pubs'][0][2],np.load(d/'submitted.npy'))
        assert j.backend().name==rec['backend']
        if 'id' in rec: assert rec['id']==j.job_id()
        else:
            rec.update(id=j.job_id(),status='submitted',reconciled=True)
            save(d/'record.json',rec)
            log(f'Recovered IBM job {i} as {j.job_id()} by tag and parameter equality.')
if __name__=='__main__':
    try: reconcile(int(sys.argv[1]))
    except Exception as e: print(type(e).__name__);sys.exit(1)
