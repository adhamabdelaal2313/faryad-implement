"""Phase 2: Run 16-job (8 sessions x 2 jobs) live ibm_fez audit on 320 synthetic RFQ events across 3 keys."""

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

AUDIT_DIR = FARYAD_DIR / "experiments" / "synthetic_ibm_fez"
HW_DIR = AUDIT_DIR / "hardware"
HW_DIR.mkdir(parents=True, exist_ok=True)
PILOT_PROOF = AUDIT_DIR / "pilot" / "pilot_proof.json"
LOG_FILE = AUDIT_DIR / "phase2_hardware.log"
HW_LOG_JSON = AUDIT_DIR / "hardware_log.json"

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from hsbcrep import cryptofill as CF, design as D, hardware as LH, pqfm

SHOTS = 1024
HARD_CAP_S = 510.0  # 8.5 minutes max consumed per key (strictly < 600s = 10 min)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def main() -> None:
    with LOG_FILE.open("a", encoding="utf-8") as fh:
        def log(msg: str) -> None:
            print(msg, flush=True)
            fh.write(msg + "\n")
            fh.flush()

        log(f"\n=== Phase 2 Live Hardware Run started at {utc_now()} ===")

        # 1. Load synthetic dataset & build deterministic 320-event (8 days x 40/day) cohort
        df = pd.read_csv(DATA_CSV)
        X_raw = df.drop(columns=["t", "day", "y"]).to_numpy(dtype=np.float64)
        day_all = df["day"].to_numpy(dtype=np.int64)
        t_ms_all = np.round(df["t"].to_numpy(dtype=np.float64) * 86_400_000).astype(np.int64)
        y_all = df["y"].to_numpy(dtype=int)
        n_feat = X_raw.shape[1]

        J_all_full, _, _ = CF.hsbc_scale(X_raw)
        rng = np.random.default_rng(2026)
        cohort = np.concatenate([np.sort(rng.choice(np.flatnonzero(day_all == d), size=40, replace=False)) for d in range(8)])
        cohort = cohort[np.argsort(t_ms_all[cohort], kind="stable")]

        ev_sub = pd.DataFrame(
            {
                "orig_idx": cohort,
                "t": t_ms_all[cohort],
                "day": day_all[cohort],
                "y": y_all[cohort],
            }
        )
        J_sub = J_all_full[cohort]
        X_sub = X_raw[cohort]
        assert ev_sub["day"].nunique() == 8 and len(ev_sub) == 320
        assert np.isfinite(J_sub).all() and np.isfinite(X_sub).all()

        sched = D.make_schedule(ev_sub, np.arange(320), n_sessions=8, jobs=2, anchor=None, seed=11)
        assert len(sched) == 960  # 320 events x 3 arms (C, N, R)

        np.save(AUDIT_DIR / "cohort_orig_idx.npy", cohort)
        np.save(AUDIT_DIR / "X_classical_320.npy", X_sub)
        np.save(AUDIT_DIR / "J_320.npy", J_sub)
        ev_sub.to_csv(AUDIT_DIR / "events_320.csv", index=False)
        sched.to_csv(AUDIT_DIR / "schedule_320.csv", index=False)
        log(f"Cohort ready: 320 events (days 0..7, pos_rate={ev_sub.y.mean():.4f}), schedule={len(sched)} rows across 16 jobs")

        # 2. Authenticate all 3 IBM keys (ZERO token logging)
        keys = [ln.strip() for ln in API_TXT.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(keys) == 3, f"Expected 3 keys in api ibm.txt, found {len(keys)}"

        from qiskit_ibm_runtime import QiskitRuntimeService

        services = {}
        backends = {}
        for k_idx, token in enumerate(keys, 1):
            svc = QiskitRuntimeService(channel="ibm_quantum_platform", token=token)
            bk = svc.backend("ibm_fez")
            st = bk.status()
            u = svc.usage()
            consumed = float(u.get("usage_consumed_seconds", 0))
            rem = float(u.get("usage_remaining_seconds", 0))
            log(f"Key #{k_idx} OK | ibm_fez operational={st.operational}, pending={st.pending_jobs} | consumed={consumed:.1f}s, remaining={rem:.1f}s")
            assert st.operational, f"ibm_fez not operational on Key #{k_idx}"
            services[k_idx] = svc
            backends[k_idx] = bk

        # 3. Reuse exact 129-qubit chain from Phase 1 pilot & build ISA circuit
        pilot_info = json.loads(PILOT_PROOF.read_text(encoding="utf-8"))
        chain = pilot_info["chain"]
        ops = pqfm.pqfm(129, n_feat, "longer")
        isa, cols, obs = LH.build_isa(129, ops, n_feat, chain, backends[1], seed=0)
        cz_count, cz_depth = LH.two_q_count(isa)
        LH.save_json(AUDIT_DIR / "chain.json", {"chain": chain, "cz_count": cz_count, "cz_depth": cz_depth, "n_feat": n_feat})
        log(f"129q ISA built: CZs={cz_count}, depth={cz_depth}")

        # 4. Load/init persistent hardware log (resume-safe)
        hw_log = LH.load_json(HW_LOG_JSON, {"backend": "ibm_fez", "shots": SHOTS, "hard_cap_s": HARD_CAP_S, "jobs": {}})

        # Collect any previously submitted but uncollected jobs first (for resume safety)
        for job_key, rec in list(hw_log["jobs"].items()):
            if not rec.get("collected") and rec.get("job_id"):
                k_idx = int(rec["key_idx"])
                job = services[k_idx].job(rec["job_id"])
                st_str = str(job.status())
                log(f"Resuming uncollected {job_key} ({rec['job_id']} on Key #{k_idx}): status={st_str}")
                while st_str not in ("DONE", "ERROR", "CANCELLED"):
                    time.sleep(10)
                    st_str = str(job.status())
                if st_str == "DONE":
                    (evs, std), = LH.unpack(job.result(), [129])
                    s_num, j_num = rec["session"], rec["job"]
                    np.save(HW_DIR / f"s{s_num}_j{j_num}_evs.npy", evs)
                    np.save(HW_DIR / f"s{s_num}_j{j_num}_std.npy", std)
                    rec["job_usage_s"] = float(job.usage())
                    rec["metrics"] = job.metrics()
                    rec["usage_after"] = services[k_idx].usage()
                    rec["collect_utc"] = utc_now()
                    rec["collected"] = True
                    LH.save_json(HW_LOG_JSON, hw_log)
                    log(f"Collected resumed {job_key}: usage={rec['job_usage_s']:.2f}s")

        # Job-to-key schedule: balanced 5 / 6 / 5 jobs across Keys #1, #2, #3
        rounds = [
            [(1, 0, 0), (2, 0, 1), (3, 1, 0)],
            [(1, 1, 1), (2, 2, 0), (3, 2, 1)],
            [(1, 3, 0), (2, 3, 1), (3, 4, 0)],
            [(1, 4, 1), (2, 5, 0), (3, 5, 1)],
            [(1, 6, 0), (2, 6, 1), (3, 7, 0)],
            [(2, 7, 1)],
        ]

        saved_cal_sessions = set()
        for r_idx, batch in enumerate(rounds, 1):
            pending_batch = []
            for k_idx, s_sched, j_idx in batch:
                s_num = s_sched + 1
                job_key = f"s{s_num}_j{j_idx}"
                if hw_log["jobs"].get(job_key, {}).get("collected"):
                    log(f"[Round {r_idx}] {job_key} already collected — skipping")
                    continue

                rows = sched[(sched.session == s_sched) & (sched.job == j_idx)].reset_index(drop=True)
                est_sec = len(rows) * 1.2 + 8.0
                svc = services[k_idx]
                bk = backends[k_idx]
                u_before = svc.usage()
                consumed = float(u_before.get("usage_consumed_seconds", 0))
                rem = float(u_before.get("usage_remaining_seconds", 0))

                if consumed + est_sec > HARD_CAP_S or rem < 110.0:
                    raise RuntimeError(
                        f"CAP GUARD on Key #{k_idx} before {job_key}: consumed={consumed:.1f}s, "
                        f"est={est_sec:.1f}s, cap={HARD_CAP_S:.1f}s, rem={rem:.1f}s"
                    )

                if s_num not in saved_cal_sessions:
                    cal_path = HW_DIR / f"calibration_s{s_num}.json"
                    if not cal_path.exists():
                        try:
                            LH.save_json(cal_path, bk.properties().to_dict())
                        except Exception:
                            pass
                    saved_cal_sessions.add(s_num)

                V = J_sub[rows.event.values][:, cols].copy()
                V[rows.null.values.astype(bool)] = 0.0
                assert V.shape == (len(rows), n_feat) and np.isfinite(V).all()

                est = LH.make_estimator(bk, SHOTS, hardware=True)
                sub_utc = utc_now()
                job = est.run([(isa, obs, V)])
                jid = job.job_id()
                log(
                    f"[Round {r_idx}] SUBMITTED {job_key} on Key #{k_idx} | job_id={jid} | "
                    f"rows={len(rows)} | consumed_before={consumed:.1f}s | {sub_utc}"
                )

                hw_log["jobs"][job_key] = {
                    "session": s_num,
                    "schedule_session": s_sched,
                    "job": j_idx,
                    "key_idx": k_idx,
                    "job_id": jid,
                    "submit_utc": sub_utc,
                    "calibration": LH.calibration_stamp(bk),
                    "events": rows.event.tolist(),
                    "arms": rows.arm.tolist(),
                    "null": rows.null.astype(bool).tolist(),
                    "usage_before": u_before,
                    "collected": False,
                }
                LH.save_json(HW_LOG_JSON, hw_log)
                pending_batch.append((job_key, k_idx, s_num, j_idx, job))

            if not pending_batch:
                continue

            # Poll all active jobs in this round
            t_poll = time.perf_counter()
            remaining_jobs = list(pending_batch)
            last_statuses = {}
            while remaining_jobs:
                still_waiting = []
                for item in remaining_jobs:
                    job_key, k_idx, s_num, j_idx, job = item
                    st_str = str(job.status())
                    if last_statuses.get(job_key) != st_str:
                        log(f"[{utc_now()}] {job_key} ({job.job_id()}): {st_str}")
                        last_statuses[job_key] = st_str
                    if st_str == "DONE":
                        (evs, std), = LH.unpack(job.result(), [129])
                        assert evs.shape == (len(hw_log["jobs"][job_key]["events"]), 3, 129)
                        assert np.isfinite(evs).all() and np.isfinite(std).all()
                        np.save(HW_DIR / f"s{s_num}_j{j_idx}_evs.npy", evs)
                        np.save(HW_DIR / f"s{s_num}_j{j_idx}_std.npy", std)

                        usage_s = float(job.usage())
                        metrics = job.metrics()
                        u_after = services[k_idx].usage()
                        rec = hw_log["jobs"][job_key]
                        rec["job_usage_s"] = usage_s
                        rec["metrics"] = metrics
                        rec["usage_after"] = u_after
                        rec["collect_utc"] = utc_now()
                        rec["collected"] = True
                        LH.save_json(HW_LOG_JSON, hw_log)
                        log(
                            f"COLLECTED {job_key} (Key #{k_idx}) | job_usage={usage_s:.2f}s | "
                            f"Key #{k_idx} consumed_after={float(u_after.get('usage_consumed_seconds', 0)):.1f}s "
                            f"(rem={float(u_after.get('usage_remaining_seconds', 0)):.1f}s)"
                        )
                    elif st_str in ("ERROR", "CANCELLED"):
                        hw_log["jobs"][job_key]["status"] = st_str
                        LH.save_json(HW_LOG_JSON, hw_log)
                        raise RuntimeError(f"Job {job_key} ({job.job_id()}) failed with status={st_str}")
                    else:
                        still_waiting.append(item)
                remaining_jobs = still_waiting
                if remaining_jobs:
                    if time.perf_counter() - t_poll > 1500:
                        raise TimeoutError(f"Timed out waiting for round {r_idx}")
                    time.sleep(10)

        # Final summary across all 3 keys
        log("\n=== Phase 2 Final Usage Summary Across All 3 Keys ===")
        total_billed = 0.0
        for k_idx in (1, 2, 3):
            u = services[k_idx].usage()
            c = float(u.get("usage_consumed_seconds", 0))
            r = float(u.get("usage_remaining_seconds", 0))
            total_billed += c
            log(f"  Key #{k_idx}: consumed={c:.1f}s ({c / 60:.2f} min) | remaining={r:.1f}s ({r / 60:.2f} min) | under_10m_cap={c < 600.0}")
        log(f"Total QPU time consumed across all 3 keys (incl. Phase 1 pilot): {total_billed:.1f}s ({total_billed / 60:.2f} min)")
        log(f"=== Phase 2 Live Hardware Run finished cleanly at {utc_now()} ===")


if __name__ == "__main__":
    main()
