"""Phase 0: Classical baseline on synthetic RFQ data + 0-second read-only IBM Quantum key check."""

from datetime import datetime
from pathlib import Path
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

FARYAD_DIR = Path(__file__).resolve().parent.parent
CODE_DIR = FARYAD_DIR / "vendor" / "hardware-qml-audit"
DATA_CSV = FARYAD_DIR / "data" / "fgp_regime_c_faryad_ready.csv"
API_TXT = FARYAD_DIR / "api ibm.txt"
OUT_DIR = FARYAD_DIR / "experiments" / "synthetic_ibm_fez"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_PATH = OUT_DIR / "phase0_report.log"

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from hsbcrep import backtest as BT, hardware as LH


def main() -> None:
    with LOG_PATH.open("w", encoding="utf-8") as fh:
        def log(msg: str) -> None:
            print(msg, flush=True)
            fh.write(msg + "\n")
            fh.flush()

        log(f"=== Phase 0 Check started at {datetime.now().isoformat(timespec='seconds')} ===")
        log("Mode: READ-ONLY IBM check + local classical ML baseline (0.0 QPU seconds used)\n")

        # 1. Load synthetic data & verify timestamp conversion
        df = pd.read_csv(DATA_CSV)
        t_days = df["t"].to_numpy(dtype=np.float64)
        t_ms = np.round(t_days * 86_400_000).astype(np.int64)
        day = df["day"].to_numpy(dtype=np.int64)
        y = df["y"].to_numpy(dtype=int)
        X = df.drop(columns=["t", "day", "y"]).to_numpy(dtype=np.float64)
        log(f"Loaded synthetic dataset: shape={X.shape}, days={int(day.min())}..{int(day.max())}, pos_rate={y.mean():.4f}")
        log(f"Converted float days -> t_ms: min={t_ms.min()}, max={t_ms.max()}, strictly_monotonic={bool(np.all(np.diff(t_ms) >= 0))}")

        # Full 4,136-row 5-fold CV sanity check
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=1.0))
        xgb = XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, eval_metric="logloss", n_jobs=-1, random_state=0)
        p_lr = cross_val_predict(lr, X, y, cv=cv, method="predict_proba")[:, 1]
        p_xgb = cross_val_predict(xgb, X, y, cv=cv, method="predict_proba")[:, 1]
        log(f"Full 4,136-row 5-fold CV AUC: LR(C=1)={roc_auc_score(y, p_lr):.4f} | XGB(d=3)={roc_auc_score(y, p_xgb):.4f}")

        # Sample 8-day cohort of 400 events (days 0..7, 50/day, seed=2026) and run Faryad rolling backtest
        rng = np.random.default_rng(2026)
        idx_list = []
        for d in range(8):
            pool = np.flatnonzero(day == d)
            pick = np.sort(rng.choice(pool, size=50, replace=False))
            idx_list.append(pick)
        sub = np.concatenate(idx_list)
        sub = sub[np.argsort(t_ms[sub], kind="stable")]

        BT.N_JOBS = -1
        FAST = {k: BT.families()[k] for k in ("LR", "XGB")}
        t0 = time.perf_counter()
        pred = BT.rolling(X[sub], y[sub], t_ms[sub], day[sub], n_train=144, block=16, blind_days=0, fams=FAST, seed=0)
        dt = time.perf_counter() - t0
        summ = BT.summarize(pred)
        log(
            f"400-event 8-day rolling backtest (n_train=144, block=16, blind=0d): "
            f"pooled_auc={summ['pooled_auc']:.4f}, median_day_auc={summ['median_day_auc']:.4f}, "
            f"test_n={summ['n']}, cohort_pos_rate={y[sub].mean():.4f} ({dt:.1f}s)"
        )

        # 2. Read-only IBM Quantum key & backend check (NEVER print tokens)
        log("\n=== IBM Quantum Read-Only Key & Backend Check (0 QPU seconds spent) ===")
        from qiskit_ibm_runtime import QiskitRuntimeService

        keys = [line.strip() for line in API_TXT.read_text(encoding="utf-8").splitlines() if line.strip()]
        log(f"Found {len(keys)} API keys in api ibm.txt (secrets strictly redacted).")

        chains_path = CODE_DIR / "outputs" / "chains129.json"
        chains129 = json.loads(chains_path.read_text()) if chains_path.exists() else []

        for idx, token in enumerate(keys, 1):
            log(f"\n--- Key #{idx} ---")
            service = None
            last_err = None
            for ch in ("ibm_quantum_platform", "ibm_cloud"):
                try:
                    service = QiskitRuntimeService(channel=ch, token=token)
                    log(f"  Auth OK via channel={ch!r}")
                    break
                except Exception as exc:
                    msg = str(exc).replace(token, "[REDACTED]")
                    last_err = f"{type(exc).__name__}: {msg[:240]}"
            if service is None:
                log(f"  Auth FAILED: {last_err}")
                continue

            try:
                usage = service.usage()
                log(f"  Usage info: {json.dumps(usage, default=str)}")
            except Exception as exc:
                log(f"  Usage lookup error: {type(exc).__name__}: {str(exc)[:180]}")

            try:
                backends = service.backends(operational=True, simulator=False)
                log(f"  Operational QPUs ({len(backends)}):")
                for b in sorted(backends, key=lambda bk: (-bk.num_qubits, bk.name)):
                    try:
                        st = b.status()
                        pending = st.pending_jobs
                    except Exception:
                        pending = "?"
                    proc = getattr(b, "processor_type", {}) or {}
                    fam = proc.get("family", "?") if isinstance(proc, dict) else str(proc)
                    rev = proc.get("revision", "") if isinstance(proc, dict) else ""
                    log(f"    - {b.name:<18s} | {b.num_qubits:>3d} qubits | {fam} {rev} | pending_jobs={pending}")

                if idx == 1 and chains129:
                    # Prefer ibm_fez if present, else highest-qubit Heron backend
                    target_b = None
                    for b in backends:
                        if b.name == "ibm_fez":
                            target_b = b
                            break
                    if target_b is None and backends:
                        target_b = max(backends, key=lambda bk: bk.num_qubits)
                    if target_b is not None:
                        try:
                            ch_best, score, n_fit = LH.choose_chain(target_b, chains129)
                            log(f"  Read-only 129q chain check on {target_b.name}: {n_fit} candidate chains fit, best score={score:.4f}")
                        except Exception as exc:
                            log(f"  Read-only 129q chain check on {target_b.name}: {type(exc).__name__}: {exc}")
            except Exception as exc:
                log(f"  Backend list error: {type(exc).__name__}: {str(exc)[:200]}")

        log(f"\n=== Phase 0 Check finished cleanly at {datetime.now().isoformat(timespec='seconds')} ===")


if __name__ == "__main__":
    main()
