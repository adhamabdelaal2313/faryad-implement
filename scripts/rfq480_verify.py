"""Verify IBM's retrieved inputs, output ordering and circuit against the local submission."""
from rfq480 import *
from qiskit import qpy

def verify_one(i):
    d=OUT/f'job{i}'
    rec=read(d/'record.json')
    audit=read(d/'readback.json')
    assert rec['id']==audit['job_id'] and audit['backend']=='ibm_fez'
    assert f'rfq480-data-{i}' in audit['tags']
    info=read(OUT/'circuit.json')
    with (OUT/'transpiled.qpy').open('rb') as f: local=qpy.load(f)[0]
    with (d/'ibm_circuit.qpy').open('rb') as f: remote=qpy.load(f)[0]
    assert local==remote and audit['circuit_equal']
    assert list(remote.layout.final_index_layout())==read(OUT/'design.json')['chain']
    obs=read(d/'ibm_observables.json')
    for k,label in enumerate(LABELS):
        q=read(OUT/'design.json')['chain'][int(label[1:])]
        expected='I'*(remote.num_qubits-1-q)+label[0]+'I'*q
        assert obs[k]==[{expected:1}]
    options=read(d/'ibm_options.json')
    meta=read(d/'metadata.json')
    assert options['default_shots']==meta['pub']['shots']==1024
    assert all(meta['result']['twirling'][k] for k in ('enable_gates','enable_measure'))
    assert meta['result']['resilience']['measure_mitigation']
    assert not meta['result']['resilience']['zne_mitigation']
    events=pd.read_csv(d/'rows.csv').event
    V=np.load(d/'ibm_bindings.npy')
    np.testing.assert_array_equal(V,np.load(OUT/'J.npy')[events][:,info['columns']])
    np.testing.assert_array_equal(V,np.load(d/'submitted.npy'))
    with np.load(d/'ibm_native.npz') as native:
        for key,fn in [('evs','evs.npy'),('stds','std.npy')]:
            np.testing.assert_array_equal(native[key].T,np.load(d/fn).reshape(60,387))
    return dict(batch=i,job_id=rec['id'],shots=meta['pub']['shots'],inputs_checked=V.size,
               axes_checked=len(obs),values_checked=native_count(),errors_checked=native_count(),
               calibration=audit['job_calibration'],retrieved_utc=audit['checked'])

def native_count(): return 60*387

if __name__=='__main__':
    for i in range(1,9):
        print(verify_one(i))
