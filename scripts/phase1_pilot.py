"""Phase 1: Tiny 24-row pilot on ibm_fez (Key #1 only) with strict <=510s guard and full proof logging."""

from datetime import datetime, timezone
from pathlib import Path
import json
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

FARYAD_DIR = Path(__file__).resolve().parent.parent
CODE_DIR = FARYAD_DIR / "vendor" / "hardware-qml-audit"
DATA_CSV = FARYAD_DIR / "data" / "fgp_regime_c_faryad_ready.csv"
API_TXT = FARYAD_DIR / "api ibm.txt"
PILOT_DIR = FARYAD_DIR / "experiments" / "synthetic_ibm_fez" / "pilot"
PILOT_DIR.mkdir(parents=True, exist_ok=True)
LOG_PATH = PILOT_DIR / "pilot_run.log"
PROOF_PATH = PILOT_DIR / "pilot_proof.json"

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from hsbcrep import cryptofill as CF, hardware as LH, pauliprop as PP, pqfm

SHOTS = 1024
HARD_CAP_S = 510.0  # 8.5 minutes max consumed per 10-minute key


def main() -> None:
    with LOG_PATH.open("w", encoding="utf-8") as fh:
        def log(msg: str) -> None:
            print(msg, flush=True)
            fh.write(msg + "\n")
            fh.flush()

        def utc_now() -> str:
            return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        log(f"=== Phase 1 Tiny Pilot started at {utc_now()} ===")

        # 1. Load synthetic data & build 8-day 400-event cohort (days 0..7, 50/day, seed=2026)
        df = pd.read_csv(DATA_CSV)
        X_raw = df.drop(columns=["t", "day", "y"]).to_numpy(dtype=np.float64)
        day = df["day"].to_numpy(dtype=np.int64)
        t_ms = np.round(df["t"].to_numpy(dtype=np.float64) * 86_400_000).astype(np.int64)
        y = df["y"].to_numpy(dtype=int)

        n_feat = X_raw.shape[1]
        J_all, mu, sd = CF.hsbc_scale(X_raw)
        assert np.isfinite(J_all).all() and J_all.shape == (len(df), n_feat)

        rng = np.random.default_rng(2026)
        cohort = np.concatenate([np.sort(rng.choice(np.flatnonzero(day == d), size=50, replace=False)) for d in range(8)])
        cohort = cohort[np.argsort(t_ms[cohort], kind="stable")]

        pilot_events = cohort[:8]
        # 24 rows: 8 R (shuffled copy), 8 C (time order), 8 N (zero-data null)
        r_events = np.random.default_rng(11).permutation(pilot_events)
        row_events = np.concatenate([r_events, pilot_events, pilot_events])
        row_arms = ["R"] * 8 + ["C"] * 8 + ["N"] * 8
        null_mask = np.array([a == "N" for a in row_arms], dtype=bool)
        log(f"Prepared pilot cohort: 8 events -> 24 circuit rows (8 R, 8 C, 8 N), n_feat={n_feat}, shots={SHOTS}")

        # 2. Authenticate Key #1 ONLY (strictly zero token logging)
        keys = [ln.strip() for ln in API_TXT.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(keys) >= 1, "No API keys found in api ibm.txt"
        from qiskit_ibm_runtime import QiskitRuntimeService

        service = QiskitRuntimeService(channel="ibm_quantum_platform", token=keys[0])
        usage_before = service.usage()
        consumed_before = float(usage_before.get("usage_consumed_seconds", 0))
        rem_before = float(usage_before.get("usage_remaining_seconds", 0))
        log(f"Key #1 authenticated | consumed_before={consumed_before:.1f}s | remaining_before={rem_before:.1f}s | hard_cap={HARD_CAP_S:.1f}s")
        assert consumed_before < HARD_CAP_S, f"Key #1 already at {consumed_before}s >= {HARD_CAP_S}s"
        assert rem_before >= 120.0, f"Insufficient remaining QPU seconds: {rem_before}s"

        backend = service.backend("ibm_fez")
        st = backend.status()
        log(f"Backend: {backend.name} | operational={st.operational} | pending_jobs={st.pending_jobs}")
        assert st.operational, "ibm_fez is not operational"

        # 3. Choose 129-qubit chain & build ISA circuit
        chains129 = json.loads((CODE_DIR / "outputs" / "chains129.json").read_text())
        chain, chain_score, n_fit = LH.choose_chain(backend, chains129)
        cal_stamp = LH.calibration_stamp(backend)
        ops = pqfm.pqfm(129, n_feat, "longer")
        isa, cols, obs = LH.build_isa(129, ops, n_feat, chain, backend, seed=0)
        cz_count, cz_depth = LH.two_q_count(isa)
        log(f"129q chain chosen (score={chain_score:.4f}, calibration={cal_stamp}) | CZs={cz_count}, depth={cz_depth}")

        try:
            LH.save_json(PILOT_DIR / "calibration_pilot.json", backend.properties().to_dict())
            log("Saved pilot/calibration_pilot.json")
        except Exception as exc:
            log(f"Warning: calibration snapshot not saved ({type(exc).__name__})")

        V = J_all[row_events][:, cols].copy()
        V[null_mask] = 0.0
        assert V.shape == (24, n_feat) and np.isfinite(V).all()

        # 4. Submit 1 single job & immediately persist Job ID
        est = LH.make_estimator(backend, SHOTS, hardware=True)
        submit_utc = utc_now()
        job = est.run([(isa, obs, V)])
        job_id = job.job_id()
        log(f"SUBMITTED 1 job to ibm_fez | job_id={job_id} | submit_utc={submit_utc}")

        proof = {
            "phase": "phase1_pilot",
            "key_used": "Key #1",
            "backend": backend.name,
            "job_id": job_id,
            "submit_utc": submit_utc,
            "calibration": cal_stamp,
            "shots": SHOTS,
            "n_qubits": 129,
            "n_features": n_feat,
            "n_rows": 24,
            "pilot_events": pilot_events.tolist(),
            "row_events": row_events.tolist(),
            "row_arms": row_arms,
            "cz_count": cz_count,
            "cz_depth": cz_depth,
            "chain": chain,
            "chain_score": float(chain_score),
            "usage_before": usage_before,
            "status": "SUBMITTED",
        }
        LH.save_json(PROOF_PATH, proof)

        # 5. Poll until completion (10s interval, max 15 min)
        t_wait = time.perf_counter()
        last_status = None
        while True:
            cur_status = str(job.status())
            if cur_status != last_status:
                log(f"[{utc_now()}] Job {job_id} status: {cur_status}")
                last_status = cur_status
            if cur_status == "DONE":
                break
            if cur_status in ("ERROR", "CANCELLED"):
                proof["status"] = cur_status
                LH.save_json(PROOF_PATH, proof)
                raise RuntimeError(f"Job {job_id} ended with status {cur_status}")
            if time.perf_counter() - t_wait > 900:
                raise TimeoutError(f"Timed out waiting for job {job_id}")
            time.sleep(10)

        # 6. Collect & verify outputs + exact IBM billing
        (evs, std), = LH.unpack(job.result(), [129])
        assert evs.shape == (24, 3, 129) and std.shape == (24, 3, 129)
        assert np.isfinite(evs).all() and np.isfinite(std).all()
        np.save(PILOT_DIR / "pilot_evs.npy", evs)
        np.save(PILOT_DIR / "pilot_std.npy", std)

        usage_s = float(job.usage())
        metrics = job.metrics()
        usage_after = service.usage()
        consumed_after = float(usage_after.get("usage_consumed_seconds", 0))
        rem_after = float(usage_after.get("usage_remaining_seconds", 0))
        log(f"COLLECTED job {job_id} | job_usage_s={usage_s:.2f}s | Key #1 consumed_after={consumed_after:.1f}s | remaining_after={rem_after:.1f}s")

        # 7. Exact noiseless PQFM check on the 8 pilot events
        t_pp = time.perf_counter()
        nl_r, dr_r, _ = PP.projections_pp(129, ops, J_all[r_events], tol=1e-6)
        nl_c, _, _ = PP.projections_pp(129, ops, J_all[pilot_events], tol=1e-6)
        log(f"Computed exact noiseless PauliProp for 8 events in {time.perf_counter() - t_pp:.2f}s (max dropped weight={dr_r.max():.2e})")

        hw_r = evs[:8]
        hw_c = evs[8:16]
        hw_n = evs[16:24]
        corr_r = float(np.corrcoef(hw_r.ravel(), nl_r.ravel())[0, 1])
        corr_c = float(np.corrcoef(hw_c.ravel(), nl_c.ravel())[0, 1])
        shot_sd = 1.0 / np.sqrt(SHOTS)
        null_within_sd = float(np.median(hw_n.reshape(8, -1).std(axis=0, ddof=1)))
        log(f"Live ibm_fez vs noiseless overall correlation: R={corr_r:.4f} | C={corr_c:.4f}")
        log(f"Null arm within-job median SD={null_within_sd:.4f} vs shot_sd={shot_sd:.4f} (ratio={null_within_sd / shot_sd:.3f})")

        # 8. Safe Phase 2 sizing calculation (<= 510s per key)
        sec_per_row = usage_s / 24.0
        rem_key1_safe = max(0.0, HARD_CAP_S - consumed_after)
        rem_key2_safe = HARD_CAP_S
        rem_key3_safe = HARD_CAP_S
        total_safe_s = rem_key1_safe + rem_key2_safe + rem_key3_safe
        log(f"Measured pilot cost: {sec_per_row:.3f} s/row ({usage_s:.2f}s for 24 rows)")
        log(f"Remaining safe budget (<= 510s/key): Key1={rem_key1_safe:.1f}s, Key2={rem_key2_safe:.1f}s, Key3={rem_key3_safe:.1f}s | Total={total_safe_s:.1f}s")

        proof.update(
            {
                "status": "COLLECTED",
                "collect_utc": utc_now(),
                "job_usage_s": usage_s,
                "metrics": metrics,
                "usage_after": usage_after,
                "sec_per_row": sec_per_row,
                "hw_vs_noiseless_corr_R": corr_r,
                "hw_vs_noiseless_corr_C": corr_c,
                "null_within_job_median_sd": null_within_sd,
                "shot_sd": shot_sd,
            }
        )
        LH.save_json(PROOF_PATH, proof)
        log("=== Phase 1 Tiny Pilot completed cleanly ===")


if __name__ == "__main__":
    main()
