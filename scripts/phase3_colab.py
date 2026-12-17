"""Phase 3 (Colab-portable): Compute noiseless PQFM + run full H5 & H6 audit on 320 synthetic RFQ events."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import json
import sys
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, permutation_test_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

N_BOOT = 2000
N_PERM = 200
SHOTS = 1024
SD_SHOT = 1.0 / np.sqrt(SHOTS)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _build_torch_sim(device_str: str):
    """Build PyTorch complex128 light-cone simulator matching hsbcrep.lightcone."""
    import torch

    device = torch.device(device_str)
    cdtype = torch.complex128
    fdtype = torch.float64

    H_mat = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=cdtype, device=device) / np.sqrt(2.0)
    ZZ_mat = torch.tensor([[1.0, -1.0], [-1.0, 1.0]], dtype=fdtype, device=device)
    CZ_mat = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=cdtype, device=device)
    EYE4 = torch.eye(4, dtype=cdtype, device=device)
    P_XX = torch.kron(
        torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=cdtype, device=device),
        torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=cdtype, device=device),
    )
    P_YY = torch.kron(
        torch.tensor([[0.0, -1.0j], [1.0j, 0.0]], dtype=cdtype, device=device),
        torch.tensor([[0.0, -1.0j], [1.0j, 0.0]], dtype=cdtype, device=device),
    )
    P_KRON = {"rxx": P_XX, "ryy": P_YY}

    def angles_t(op, X_t):
        a = torch.full((X_t.shape[0],), float(op.coeff), dtype=fdtype, device=device)
        for f in op.feats:
            a = a * X_t[:, f]
        return a

    def bshape(N, m, qs):
        sh = [N] + [1] * m
        for q in qs:
            sh[q + 1] = 2
        return sh

    def apply_1q(psi, U, q):
        v = psi.movedim(q + 1, 0)
        a, b = v[0].clone(), v[1].clone()
        if U.ndim == 2:
            v[0] = U[0, 0] * a + U[0, 1] * b
            v[1] = U[1, 0] * a + U[1, 1] * b
        else:
            ex = (slice(None),) + (None,) * (psi.ndim - 2)
            v[0] = U[:, 0, 0][ex] * a + U[:, 0, 1][ex] * b
            v[1] = U[:, 1, 0][ex] * a + U[:, 1, 1][ex] * b
        return psi

    def apply_diag(psi, phase, qs):
        N, m = psi.shape[0], psi.ndim - 1
        if len(qs) == 2 and qs[0] > qs[1]:
            phase, qs = phase.transpose(1, 2), qs[::-1]
        psi *= phase.reshape(bshape(N, m, qs))
        return psi

    def apply_2q(psi, U, q0, q1):
        psi = psi.movedim((q0 + 1, q1 + 1), (1, 2))
        psi = torch.einsum("nabcd,ncd...->nab...", U, psi)
        return psi.movedim((1, 2), (q0 + 1, q1 + 1)).contiguous()

    def rot(axis, a):
        c = torch.cos(a / 2).to(cdtype)
        s = torch.sin(a / 2).to(cdtype)
        U = torch.zeros((a.shape[0], 2, 2), dtype=cdtype, device=device)
        U[:, 0, 0] = c
        U[:, 1, 1] = c
        if axis == "rx":
            U[:, 0, 1] = -1j * s
            U[:, 1, 0] = -1j * s
        else:
            U[:, 0, 1] = -s
            U[:, 1, 0] = s
        return U

    def two(gate, a):
        c = torch.cos(a / 2).to(cdtype)[:, None, None]
        s = torch.sin(a / 2).to(cdtype)[:, None, None]
        U = c * EYE4 - 1j * s * P_KRON[gate]
        return U.reshape(a.shape[0], 2, 2, 2, 2)

    def run_ops_torch(ops, m, X_np):
        X_t = torch.as_tensor(X_np, dtype=fdtype, device=device)
        N = X_t.shape[0]
        psi = torch.zeros((N,) + (2,) * m, dtype=cdtype, device=device)
        psi[(slice(None),) + (0,) * m] = 1.0
        for op in ops:
            g = op.gate
            if g == "h":
                psi = apply_1q(psi, H_mat, op.qubits[0])
            elif g == "rz":
                a = angles_t(op, X_t)
                phase = torch.stack([torch.exp(-0.5j * a), torch.exp(0.5j * a)], dim=1)
                psi = apply_diag(psi, phase, op.qubits)
            elif g == "rzz":
                a = angles_t(op, X_t)
                phase = torch.exp(-0.5j * a[:, None, None] * ZZ_mat)
                psi = apply_diag(psi, phase, op.qubits)
            elif g == "cz":
                psi = apply_diag(psi, CZ_mat.unsqueeze(0).expand(N, 2, 2), op.qubits)
            elif g in ("rx", "ry"):
                psi = apply_1q(psi, rot(g, angles_t(op, X_t)), op.qubits[0])
            else:
                psi = apply_2q(psi, two(g, angles_t(op, X_t)), *op.qubits)
        return psi

    def expect_torch(psi, q):
        N = psi.shape[0]
        v = psi.movedim(q + 1, 1).reshape(N, 2, -1)
        r01 = torch.einsum("nk,nk->n", v[:, 0], v[:, 1].conj())
        z = (v[:, 0].abs() ** 2).sum(1) - (v[:, 1].abs() ** 2).sum(1)
        return torch.stack([2 * r01.real, -2 * r01.imag, z], dim=1).detach().cpu().numpy()

    return run_ops_torch, expect_torch


def compute_noiseless_pqfm(ops, J_320, LC, PP, cone_fn, log):
    """Compute exact (320, 3, 129) noiseless PQFM expectation values, using CUDA if available."""
    t_lc0 = time.perf_counter()
    P_lc_test, sizes = LC.projections(129, ops, J_320[:2], max_cone=24)
    dt_lc2 = time.perf_counter() - t_lc0
    P_pp_test, _, _ = PP.projections_pp(129, ops, J_320[:2], tol=1e-6, qubits=[0, 64, 128])
    max_diff = float(np.max(np.abs(P_lc_test[:, :, [0, 64, 128]] - P_pp_test[:, :, [0, 64, 128]])))
    log(f"LightCone check (2 events): max_cone={int(sizes.max())}, time={dt_lc2:.2f}s, max|LC - PP|={max_diff:.2e}")

    use_cuda = False
    try:
        import torch
        if torch.cuda.is_available():
            run_ops_t, expect_t = _build_torch_sim("cuda")
            test_cols = []
            for k in (0, 64, 128):
                c, sup = cone_fn(ops, k)
                m = len(sup)
                loc = {q: i for i, q in enumerate(sup)}
                local = [type(o)(o.gate, tuple(loc[q] for q in o.qubits), o.coeff, o.feats) for o in c]
                with torch.no_grad():
                    psi = run_ops_t(local, m, J_320[:2])
                    test_cols.append(expect_t(psi, loc[k]))
            cuda_test = np.stack(test_cols, axis=2)
            cuda_diff = float(np.max(np.abs(cuda_test - P_lc_test[:, :, [0, 64, 128]])))
            assert cuda_diff < 1e-11, f"CUDA verification failed: max_diff={cuda_diff}"
            log(f"CUDA GPU verified ({torch.cuda.get_device_name(0)}): max|CUDA - LC|={cuda_diff:.2e}")
            use_cuda = True
    except Exception as exc:
        log(f"CUDA unavailable or fallback triggered ({exc}); using multi-core CPU.")

    t_nl0 = time.perf_counter()
    NL = np.zeros((len(J_320), 3, 129), dtype=np.float64)
    max_cone_seen = 0

    if use_cuda:
        import torch
        run_ops_t, expect_t = _build_torch_sim("cuda")
        with torch.no_grad():
            for k in range(129):
                c, sup = cone_fn(ops, k)
                m = len(sup)
                max_cone_seen = max(max_cone_seen, m)
                loc = {q: i for i, q in enumerate(sup)}
                local = [type(o)(o.gate, tuple(loc[q] for q in o.qubits), o.coeff, o.feats) for o in c]
                chunk = max(1, (2 ** 22) // (2 ** m))
                for s in range(0, len(J_320), chunk):
                    psi = run_ops_t(local, m, J_320[s:s + chunk])
                    NL[s:s + chunk, :, k] = expect_t(psi, loc[k])
                if (k + 1) % 20 == 0 or k == 128:
                    log(f"  Noiseless CUDA progress: {k + 1}/129 qubits ({time.perf_counter() - t_nl0:.1f}s)")
    else:
        from joblib import Parallel, delayed

        def _sim_qubit(k):
            c, sup = cone_fn(ops, k)
            m = len(sup)
            loc = {q: i for i, q in enumerate(sup)}
            local = [type(o)(o.gate, tuple(loc[q] for q in o.qubits), o.coeff, o.feats) for o in c]
            chunk = max(1, (2 ** 20) // (2 ** m))
            col = np.zeros((len(J_320), 3), dtype=np.float64)
            for s in range(0, len(J_320), chunk):
                psi = LC.run_ops(local, m, J_320[s:s + chunk])
                col[s:s + chunk] = np.stack(LC._expect(psi, loc[k]), axis=1)
            return k, m, col

        log("  Running exact noiseless PQFM on CPU across all 129 qubits...")
        res_q = Parallel(n_jobs=-1, verbose=5)(delayed(_sim_qubit)(k) for k in range(129))
        for k, m, col in res_q:
            NL[:, :, k] = col
            if m > max_cone_seen:
                max_cone_seen = m

    assert NL.shape == (len(J_320), 3, 129) and np.isfinite(NL).all()
    log(f"Computed noiseless_320 in {time.perf_counter() - t_nl0:.2f}s (max_cone={max_cone_seen})")
    return NL


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/content/phase3_work"))
    args = parser.parse_args()

    root = args.root.resolve()
    if (root / "vendor" / "hardware-qml-audit" / "hsbcrep").exists():
        code_dir = root / "vendor" / "hardware-qml-audit"
        audit_dir = root / "experiments" / "synthetic_ibm_fez"
    else:
        code_dir = root
        audit_dir = root / "synth_ibm_audit"
    hw_dir = audit_dir / "hardware"
    res_dir = audit_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    log_path = audit_dir / "phase3_analysis.log"

    if str(code_dir) not in sys.path:
        sys.path.insert(0, str(code_dir))

    from hsbcrep import backtest as BT, design as D, lightcone as LC, pauliprop as PP, pqfm
    from hsbcrep.featuremap import cone as cone_fn

    with log_path.open("w", encoding="utf-8") as fh:
        def log(msg: str) -> None:
            print(msg, flush=True)
            fh.write(msg + "\n")
            fh.flush()

        total_t0 = time.perf_counter()
        log(f"=== Phase 3 Analysis started at {utc_now()} | root={root} ===")

        ev = pd.read_csv(audit_dir / "events_320.csv")
        X_cl = np.load(audit_dir / "X_classical_320.npy")
        J_320 = np.load(audit_dir / "J_320.npy")
        hw_log = json.loads((audit_dir / "hardware_log.json").read_text(encoding="utf-8"))
        n_feat = X_cl.shape[1]
        ops = pqfm.pqfm(129, n_feat, "longer")

        # 1. Exact noiseless PQFM on 320 events
        log("\n[Step 1/6] Exact noiseless PQFM simulation (320 events x 129 qubits)...")
        nl_path = audit_dir / "noiseless_320.npy"
        if nl_path.exists():
            NL = np.load(nl_path)
            log(f"Loaded cached noiseless_320.npy: shape={NL.shape}")
        else:
            NL = compute_noiseless_pqfm(ops, J_320, LC, PP, cone_fn, log)
            np.save(nl_path, NL)
            log(f"Saved {nl_path}")

        # 2. Load all 16 live ibm_fez jobs
        recs = []
        for job_key, rec in sorted(hw_log["jobs"].items(), key=lambda kv: (kv[1]["session"], kv[1]["job"])):
            assert rec.get("collected"), f"Missing collected job {job_key}"
            s_num, j_num = rec["session"], rec["job"]
            X_ev = np.load(hw_dir / f"s{s_num}_j{j_num}_evs.npy")
            Sd_ev = np.load(hw_dir / f"s{s_num}_j{j_num}_std.npy")
            for k, (e_id, arm) in enumerate(zip(rec["events"], rec["arms"])):
                recs.append(
                    {
                        "session": int(s_num),
                        "job": int(j_num),
                        "key_idx": int(rec["key_idx"]),
                        "arm": arm,
                        "event": int(e_id),
                        "X": X_ev[k],
                        "sd": Sd_ev[k],
                    }
                )
        R = pd.DataFrame(recs)
        assert len(R) == 960 and R.groupby("arm").size().to_dict() == {"C": 320, "N": 320, "R": 320}
        log(f"Loaded live hardware table R: {R.groupby('arm').size().to_dict()} across {R.groupby(['session', 'job']).ngroups} jobs")

        # 3. H5.2 Fingerprints & H5.3 / H6.1 Signal Retention vs Shot-Noise Ceiling
        log("\n[Step 2/6] Fingerprints & signal retention vs noiseless...")

        def variance_parts(df):
            X = np.stack(df.X.values).reshape(len(df), -1)
            idx = df.assign(i=range(len(df)))
            by_job = idx.groupby(["session", "job"]).i.apply(list)
            by_day = idx.groupby("session").i.apply(list)
            within = np.mean([X[ix].var(0, ddof=1) for ix in by_job if len(ix) > 1], axis=0)
            mj = {k: X[ix].mean(0) for k, ix in by_job.items()}
            between_job = np.mean(
                [
                    np.var([mj[(s, j)] for (s2, j) in mj if s2 == s], axis=0, ddof=1)
                    for s in by_day.index
                    if sum(1 for (s2, _) in mj if s2 == s) > 1
                ],
                axis=0,
            )
            md = np.stack([X[ix].mean(0) for ix in by_day])
            r = np.mean([len(ix) for ix in by_job])
            Jd = len(by_job) / len(by_day)
            sig_job = np.sqrt(np.clip(between_job - within / r, 0, None)) / SD_SHOT
            sig_day = np.sqrt(np.clip(md.var(0, ddof=1) - between_job / Jd, 0, None)) / SD_SHOT
            return {
                "within_job_sd_over_shot_sd": float(np.median(np.sqrt(within)) / SD_SHOT),
                "sigma_job_median": float(np.median(sig_job)),
                "sigma_day_median": float(np.nanmedian(sig_day)),
                "features_sigma_day_gt_1": float(np.mean(sig_day > 1)),
            }

        fp = variance_parts(R[R.arm == "N"])

        Dr = R[R.arm == "R"]
        H_arr = np.stack(Dr.X.values).reshape(len(Dr), -1)
        Sd_arr = np.stack(Dr.sd.values).reshape(len(Dr), -1)
        E_arr = NL[Dr.event.values].reshape(len(Dr), -1)
        Ec, Hc = E_arr - E_arr.mean(0), H_arr - H_arr.mean(0)
        ok = Ec.std(0) > 1e-3
        slope = (Hc[:, ok] * Ec[:, ok]).sum(0) / (Ec[:, ok] ** 2).sum(0)
        r_obs = (Ec[:, ok] * Hc[:, ok]).sum(0) / np.sqrt((Ec[:, ok] ** 2).sum(0) * (Hc[:, ok] ** 2).sum(0))
        shot = np.sqrt((Sd_arr[:, ok] ** 2).mean(0))
        r_ceiling = np.abs(slope) * Ec[:, ok].std(0) / np.sqrt(slope ** 2 * Ec[:, ok].var(0) + shot ** 2)
        q2 = {
            "signal_kept_slope_median": float(np.median(slope)),
            "corr_with_noiseless_median": float(np.median(r_obs)),
            "corr_shot_noise_ceiling_median": float(np.median(r_ceiling)),
            "residual_sd_over_shot_sd_median": float(np.median((Hc[:, ok] - slope * Ec[:, ok]).std(0) / shot)),
            "overall_corr_R": float(np.corrcoef(H_arr.ravel(), E_arr.ravel())[0, 1]),
            "n_active_features": int(ok.sum()),
        }
        fp_all = {"fingerprints_N": fp, "fidelity_R": q2}
        (res_dir / "fingerprints.json").write_text(json.dumps(fp_all, indent=2))
        log(f"H5.2 Fingerprints: {fp}")
        log(f"H6.1 Fidelity vs noiseless: {q2}")

        # 4. H5.4 & H5.5 Rolling Backtests
        log("\n[Step 3/6] H5.4 & H5.5 Rolling Backtests (0, 1, 2-day blinding)...")
        BT.N_JOBS = -1
        FAST = {k: BT.families()[k] for k in ("LR", "XGB")}

        def run_bt(X, e, blind=0, g=None, purge=False):
            o = np.argsort(ev.t.values[e], kind="stable")
            X, e = X[o], e[o]
            g = g[o] if g is not None else None
            n = len(e)
            nt = int(round(0.36 * n))
            bl = max(8, int(round(0.04 * n)))
            y_v, t_v, d_v = ev.y.values[e], ev.t.values[e], ev.day.values[e]
            rows = []
            for b0 in range(0, n, bl):
                b1 = min(b0 + bl, n)
                avail = np.flatnonzero(t_v < t_v[b0] - int(blind * 86_400_000)) if blind > 0 else np.arange(b0)
                if purge:
                    avail = avail[~np.isin(g[avail], np.unique(g[b0:b1]))]
                if len(avail) < nt or len(np.unique(y_v[avail[-nt:]])) < 2:
                    continue
                tr = avail[-nt:]
                m, name, cv_auc = BT._fit_best(X[tr], y_v[tr], FAST, 0)
                p = m.predict_proba(X[b0:b1])[:, 1]
                for k, i in enumerate(range(b0, b1)):
                    rows.append({"i": i, "event": int(e[i]), "p": float(p[k]), "y": int(y_v[i]), "day": int(d_v[i]), "model": name, "cv_auc": float(cv_auc)})
            return pd.DataFrame(rows)

        def auc_ci(p_df):
            rng = np.random.default_rng(0)
            y_v, s_v = p_df.y.values, p_df.p.values
            d = []
            for _ in range(N_BOOT):
                ix = rng.integers(0, len(p_df), len(p_df))
                if y_v[ix].min() != y_v[ix].max():
                    d.append(roc_auc_score(y_v[ix], s_v[ix]))
            lo, hi = np.percentile(d, [2.5, 97.5])
            return float(roc_auc_score(y_v, s_v)), float(lo), float(hi), int(len(p_df))

        def boot_diff(p1, p2):
            m = p1.merge(p2, on="event", suffixes=("1", "2"))
            y_v = m.y1.values
            rng = np.random.default_rng(0)
            d = []
            for _ in range(N_BOOT):
                ix = rng.integers(0, len(m), len(m))
                if y_v[ix].min() != y_v[ix].max():
                    d.append(roc_auc_score(y_v[ix], m.p1.values[ix]) - roc_auc_score(y_v[ix], m.p2.values[ix]))
            lo, hi = np.percentile(d, [2.5, 97.5])
            return float(roc_auc_score(y_v, m.p1) - roc_auc_score(y_v, m.p2)), float(lo), float(hi), int(len(m))

        def boot_vs_half(p_df):
            rng = np.random.default_rng(0)
            y_v, s_v = p_df.y.values, p_df.p.values
            d = []
            for _ in range(N_BOOT):
                ix = rng.integers(0, len(p_df), len(p_df))
                if y_v[ix].min() != y_v[ix].max():
                    d.append(roc_auc_score(y_v[ix], s_v[ix]) - 0.5)
            lo, hi = np.percentile(d, [2.5, 97.5])
            return float(roc_auc_score(y_v, s_v) - 0.5), float(lo), float(hi), int(len(p_df))

        def arm_rows(arm):
            Da = R[R.arm == arm]
            return np.stack(Da.X.values).reshape(len(Da), -1), Da.event.values

        e_ref = arm_rows("R")[1]
        Xn = NL[e_ref].reshape(len(e_ref), -1)
        Rr = R[R.arm == "R"]
        X_hyb = np.hstack([X_cl[Rr.event.values], np.stack(Rr.X.values).reshape(len(Rr), -1)])

        PRED = {
            "classical": run_bt(X_cl[e_ref], e_ref, blind=0),
            "noiseless": run_bt(Xn, e_ref, blind=0),
            "R": run_bt(*arm_rows("R"), blind=0),
            "C": run_bt(*arm_rows("C"), blind=0),
            "N": run_bt(*arm_rows("N"), blind=0),
            "classical + R": run_bt(X_hyb, Rr.event.values, blind=0),
        }

        arm_ci_rows = []
        for k, p_df in PRED.items():
            a, lo, hi, n_ev = auc_ci(p_df)
            arm_ci_rows.append({"arm": k, "auc": a, "lo": lo, "hi": hi, "n": n_ev})
        arm_ci_df = pd.DataFrame(arm_ci_rows)
        arm_ci_df.to_csv(res_dir / "results_arms_ci.csv", index=False)
        log("\n--- 0-Day Blind AUCs ---")
        log(arm_ci_df.round(4).to_string(index=False))

        ep_rows = []
        for label, p1, p2 in [
            ("1. AUC(R) - AUC(classical)", PRED["R"], PRED["classical"]),
            ("2. AUC(C) - AUC(R)", PRED["C"], PRED["R"]),
            ("3. AUC(N) - 0.5", PRED["N"], None),
            ("4. AUC(noiseless) - AUC(classical)", PRED["noiseless"], PRED["classical"]),
            ("5. AUC(classical + R) - AUC(classical)", PRED["classical + R"], PRED["classical"]),
        ]:
            b, lo, hi, n_ev = boot_vs_half(p1) if p2 is None else boot_diff(p1, p2)
            ep_rows.append({"endpoint": label, "estimate": b, "lo": lo, "hi": hi, "95% CI": f"{lo:+.3f} to {hi:+.3f}", "test events": n_ev, "declared": bool(lo > 0.05)})
        ep_df = pd.DataFrame(ep_rows)
        ep_df.to_csv(res_dir / "results_primary.csv", index=False)
        log("\n--- Primary & Paired Endpoints ---")
        log(ep_df.round(4).to_string(index=False))

        sec_rows = []
        for name, getter in (
            ("classical", lambda: (X_cl[e_ref], e_ref)),
            ("noiseless", lambda: (Xn, e_ref)),
            ("R", lambda: arm_rows("R")),
            ("C", lambda: arm_rows("C")),
            ("N", lambda: arm_rows("N")),
        ):
            Xk, ek = getter()
            for blind in (0, 1, 2):
                p_df = PRED[name] if (blind == 0 and name in PRED) else run_bt(Xk, ek, blind=blind)
                s_dict = BT.summarize(p_df)
                sec_rows.append({"input": name, "blind_days": blind, **s_dict})
        sec_df = pd.DataFrame(sec_rows)
        sec_df.to_csv(res_dir / "results_secondary.csv", index=False)
        log("\n--- Blinding Windows (0, 1, 2 days) ---")
        log(sec_df.round(4).to_string(index=False))

        # 5. H6.2 Batch Identifiability
        log("\n[Step 4/6] H6.2 Batch Identifiability...")
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=5000))
        cv5 = StratifiedKFold(5, shuffle=True, random_state=0)

        def perm_test(X_m, y_m, scoring):
            sc, perm, pval = permutation_test_score(clf, X_m, y_m, cv=cv5, scoring=scoring, n_permutations=N_PERM, random_state=0, n_jobs=-1)
            return float(round(sc, 4)), float(round(perm.mean(), 4)), float(round(pval, 4))

        job_rows = []
        for arm, feat in (("N", "hardware"), ("R", "hardware"), ("R", "classical (control)")):
            aucs, chances, ps = [], [], []
            for s in range(1, 9):
                Ds = R[(R.arm == arm) & (R.session == s)]
                Xm = np.stack(Ds.X.values).reshape(len(Ds), -1) if feat == "hardware" else X_cl[Ds.event.values]
                a, ch, pv = perm_test(Xm, Ds.job.values, "roc_auc")
                aucs.append(a); chances.append(ch); ps.append(pv)
            job_rows.append(
                {
                    "rows": f"{arm} arm, {feat}",
                    "median_job_auc": float(np.median(aucs)),
                    "per_session_aucs": aucs,
                    "sessions_p_lt_05": int(sum(p < 0.05 for p in ps)),
                }
            )

        sess_rows = []
        for arm, feat in (("N", "hardware"), ("R", "hardware"), ("R", "classical (control)")):
            Da = R[R.arm == arm]
            Xm = np.stack(Da.X.values).reshape(len(Da), -1) if feat == "hardware" else X_cl[Da.event.values]
            acc, ch, pv = perm_test(Xm, Da.session.values, "accuracy")
            sess_rows.append({"rows": f"{arm} arm, {feat}", "accuracy": acc, "chance": ch, "p": pv})

        Nn = R[R.arm == "N"]
        M_j = {(s, j): np.stack(Nn[(Nn.session == s) & (Nn.job == j)].X.values).reshape(-1, 387).mean(0) for s in range(1, 9) for j in (0, 1)}
        dj = np.stack([M_j[(s, 1)] - M_j[(s, 0)] for s in range(1, 9)])
        C_dj = np.corrcoef(dj)
        d_primes = [float(round(np.sqrt(np.sum((dj[s] / SD_SHOT) ** 2)), 1)) for s in range(8)]
        batch_out = {
            "job_within_session": job_rows,
            "session_8way": sess_rows,
            "job_diff_mean_corr_across_sessions": float(round(C_dj[~np.eye(8, dtype=bool)].mean(), 4)),
            "job_separation_d_prime": d_primes,
        }
        (res_dir / "results_batchid.json").write_text(json.dumps(batch_out, indent=2))
        log(json.dumps(batch_out, indent=2))

        # 6. H6.3 Null-slot replays: standard vs job-purged
        log("\n[Step 5/6] H6.3 Standard vs Job-Purged Null Replay...")
        Nr = R[R.arm == "N"].reset_index(drop=True).reset_index().rename(columns={"index": "row"})
        Nr["session"] = Nr.session - 1
        hw_ids = np.arange(320)
        purge_rows = []
        for order in ("random", "chronological", "by symbol" if "symbol" in ev.columns else "by outcome", "by outcome"):
            if order == "by symbol" and "symbol" not in ev.columns:
                continue
            pairs = D.reassign(Nr, ev, hw_ids, order, np.random.default_rng(0))
            rr = np.array([a for a, _ in pairs])
            e_ord = np.array([b for _, b in pairs])
            X_ord = np.stack(Nr.X.values[rr]).reshape(len(rr), -1)
            g_ord = Nr.session.values[rr] * 10 + Nr.job.values[rr]
            for purge in (False, True):
                a, lo, hi, n_ev = auc_ci(run_bt(X_ord, e_ord, blind=0, g=g_ord, purge=purge))
                purge_rows.append(
                    {
                        "submission order": order,
                        "backtest": "job-purged" if purge else "standard",
                        "AUC": round(a, 3),
                        "lo": round(lo, 3),
                        "hi": round(hi, 3),
                        "95% CI": f"{lo:.3f} to {hi:.3f}",
                        "n": n_ev,
                    }
                )
        purge_df = pd.DataFrame(purge_rows).drop_duplicates(subset=["submission order", "backtest"])
        purge_df.to_csv(res_dir / "results_purged.csv", index=False)
        log(purge_df.to_string(index=False))

        # 7. Plots (300 DPI)
        log("\n[Step 6/6] Rendering 300-DPI figures...")
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
        colors_bar = ["#4B5563", "#9CA3AF", "#2563EB", "#059669", "#DC2626", "#7C3AED"]
        y_pos = np.arange(len(arm_ci_df))
        ax1.errorbar(
            arm_ci_df["auc"],
            y_pos,
            xerr=[arm_ci_df["auc"] - arm_ci_df["lo"], arm_ci_df["hi"] - arm_ci_df["auc"]],
            fmt="none",
            ecolor="#1F2937",
            capsize=3,
            lw=1.3,
        )
        ax1.scatter(arm_ci_df["auc"], y_pos, c=colors_bar, s=55, zorder=3)
        ax1.axvline(0.5, color="#9CA3AF", ls=":", lw=1)
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(arm_ci_df["arm"], fontsize=9)
        ax1.invert_yaxis()
        ax1.set_xlabel("Pooled Out-of-Sample ROC AUC (95% CI)")
        ax1.set_title("Synthetic RFQs: Classical vs Live ibm_fez (0-Day)")
        ax1.spines[["top", "right"]].set_visible(False)

        for name, col in (("classical", "#4B5563"), ("noiseless", "#9CA3AF"), ("R", "#2563EB"), ("C", "#059669"), ("N", "#DC2626")):
            g_sub = sec_df[sec_df.input == name]
            ax2.plot(g_sub.blind_days, g_sub.pooled_auc, marker="o", color=col, lw=1.8, label=name)
        ax2.axhline(0.5, color="#9CA3AF", ls=":", lw=1)
        ax2.set_xticks([0, 1, 2])
        ax2.set_xlabel("Blinding Window (days)")
        ax2.set_ylabel("Pooled Out-of-Sample AUC")
        ax2.set_title("Synthetic RFQs Across Blinding Windows")
        ax2.legend(frameon=False, fontsize=8.5)
        ax2.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(res_dir / "fig_synth_arms_blinding.png", dpi=300)
        plt.close(fig)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
        b_labels = ["Job ID\n(N HW)", "Job ID\n(R HW)", "Job ID\n(Classical)", "8-Sess Acc\n(N HW)", "8-Sess Acc\n(R HW)", "8-Sess Acc\n(Classical)"]
        b_vals = [
            job_rows[0]["median_job_auc"],
            job_rows[1]["median_job_auc"],
            job_rows[2]["median_job_auc"],
            sess_rows[0]["accuracy"],
            sess_rows[1]["accuracy"],
            sess_rows[2]["accuracy"],
        ]
        b_cols = ["#DC2626", "#2563EB", "#6B7280", "#DC2626", "#2563EB", "#6B7280"]
        ax1.bar(np.arange(6), b_vals, color=b_cols, width=0.62)
        ax1.set_xticks(np.arange(6))
        ax1.set_xticklabels(b_labels, fontsize=7.8)
        ax1.set_ylim(0, 1.12)
        ax1.set_ylabel("CV Score (AUC / Accuracy)")
        ax1.set_title("Batch Identifiability on Live ibm_fez")
        for i, v in enumerate(b_vals):
            ax1.text(i, v + 0.025, f"{v:.2f}", ha="center", fontsize=8, fontweight="bold")
        ax1.spines[["top", "right"]].set_visible(False)

        orders = ["random", "chronological", "by outcome"]
        std_vals = [float(purge_df[(purge_df["submission order"] == o) & (purge_df["backtest"] == "standard")]["AUC"].iloc[0]) for o in orders]
        prg_vals = [float(purge_df[(purge_df["submission order"] == o) & (purge_df["backtest"] == "job-purged")]["AUC"].iloc[0]) for o in orders]
        xp = np.arange(len(orders))
        w = 0.34
        ax2.bar(xp - w / 2, std_vals, width=w, color="#DC2626", label="Standard Backtest")
        ax2.bar(xp + w / 2, prg_vals, width=w, color="#059669", label="Job-Purged Backtest")
        ax2.axhline(0.5, color="#9CA3AF", ls=":", lw=1)
        ax2.set_xticks(xp)
        ax2.set_xticklabels(["Random", "Chronological", "By Outcome"], fontsize=9)
        ax2.set_ylim(0.35, 0.95)
        ax2.set_ylabel("Null-Circuit Pooled AUC")
        ax2.set_title("Null-Circuit Replay: Standard vs Job-Purged")
        ax2.legend(frameon=False, fontsize=8.5)
        for i in range(len(orders)):
            ax2.text(xp[i] - w / 2, std_vals[i] + 0.015, f"{std_vals[i]:.3f}", ha="center", fontsize=8, fontweight="bold")
            ax2.text(xp[i] + w / 2, prg_vals[i] + 0.015, f"{prg_vals[i]:.3f}", ha="center", fontsize=8, fontweight="bold")
        ax2.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(res_dir / "fig_synth_leakage.png", dpi=300)
        plt.close(fig)

        log(f"\nSaved figures and CSVs to {res_dir}")
        log(f"=== Phase 3 Analysis finished cleanly in {time.perf_counter() - total_t0:.1f}s ===")


if __name__ == "__main__":
    main()
