"""Run Faryad's Pauli propagation on the same scaled inputs for a noiseless reference."""
from rfq480 import OUT, pqfm, now, np, save, digest
from hsbcrep import pauliprop as pp, lightcone as lc
if __name__=='__main__':
    J=np.load(OUT/'J.npy')
    ops=pqfm.pqfm(129,84,'longer')
    tol=1e-6
    P=np.zeros((480,3,129))
    D=np.zeros_like(P)
    with (OUT/'simulation.log').open('w') as f:
        for k in range(129):
            p,d,peak=pp.projections_pp(129,ops,J,tol=tol,qubits=[k])
            P[:,:,k]=p[:,:,k]
            D[:,:,k]=d[:,:,k]
            print(now(),k,'peak terms',peak[k],'max dropped weight',d.max(),file=f,flush=True)
        np.save(OUT/'ideal_approx.npy',P)
        np.save(OUT/'dropped_bound.npy',D)
        exact,sizes=lc.projections(129,ops,J[[0,479]])
        np.save(OUT/'exact_check.npy',exact)
        delta=np.abs(P[[0,479]]-exact)
        assert (delta<=D[[0,479]]+1e-10).all()
        save(OUT/'simulation.json',dict(tol=tol,events=[0,479],max_error_checked=delta.max(),
             mean_error_checked=delta.mean(),max_bound=D.max(),J_sha256=digest(OUT/'J.npy')))
        print(now(),'completed',delta.max(),file=f)
