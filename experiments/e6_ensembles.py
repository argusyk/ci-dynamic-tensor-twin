"""E6 Parallel scenario ensembles on case39.

256 random attack scenarios (2-8 targeted assets out of all 27, per-asset intensity U[0.5,1],
t0 ~ U[300,3600] s, duration 1800 s, campaign intensity U[0.5,1], p0 ~ U[0.5,0.9]),
SDIRK4-Newton (rtol 1e-5, atol 1e-8), 6 h horizon.
Timing: joblib with w = 1..6 workers (w = 1: in-process sequential; w > 1: loky process pool,
warmed before timing; pool start-up measured separately); speed-up S_w = T_1 / T_w,
efficiency E_w = S_w / w. Timings need an otherwise idle machine.
Risk outputs: E[L] and CVaR_0.95 of L_ij per criterion x subsystem; asset criticality by OLS of
total loss on asset-targeting indicators (+ controls), 2000 bootstrap resamples for 95 % CIs.
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src import solvers as S
from src.common import RES, save_json, env_info
from src.model import CyberParams, resilience_readouts
from src.plotting import CRIT, SUB
from src.scenarios import make_case39_model, breakpoints, case39_base, T_HORIZON, DUR

N_SCEN = int(sys.argv[1]) if len(sys.argv) > 1 else 256
WORKERS = [1, 2, 3, 4, 5, 6]
SEED = 6
RTOL, ATOL = 1e-5, 1e-8


def make_scenarios(n, seed):
    rng = np.random.default_rng(seed)
    _, a = case39_base(CyberParams())
    na = a.na
    scen = []
    for i in range(n):
        k = int(rng.integers(2, 9))
        tgt = np.sort(rng.choice(np.arange(na), size=k, replace=False))
        tb = np.zeros(na)
        tb[tgt] = rng.uniform(0.5, 1.0, size=k)
        scen.append({"id": i, "targets": tgt.tolist(), "theta_bar": tb,
                     "t0": float(rng.uniform(300, 3600)), "tau_c": float(rng.uniform(0.5, 1.0)),
                     "p0": float(rng.uniform(0.5, 0.9))})
    return scen


def simulate(sc):
    m, x0 = make_case39_model("E6", p0=sc["p0"], theta_bar=sc["theta_bar"], tau_c=sc["tau_c"],
                              t0=sc["t0"], dur=DUR)
    r = S.DIRK(S.sdirk4_hw(), m.f, m.jac, rtol=RTOL, atol=ATOL,
               tstops=breakpoints(m.scen)).solve(0.0, x0, T_HORIZON)
    tq = np.arange(0.0, T_HORIZON + 1e-9, 10.0)
    Y = r.sol(tq)
    Lt, stages, trec = resilience_readouts(tq, Y[:, m.os:], m.scen.t0, m.scen.dur)
    return {"id": sc["id"], "ok": bool(r.success), "L": Lt.ravel().tolist(),
            "stage_means": stages.ravel().tolist(), "t_rec": trec.ravel().tolist(),
            "steps": r.stats["steps"], "wall": r.stats["wall"],
            "c_max": float(Y[:, m.oc:m.oal].max())}


def warm(_):
    case39_base(CyberParams())
    time.sleep(0.3)
    return os.getpid()


if __name__ == "__main__":
    out = {"env": env_info(), "settings": {"n_scenarios": N_SCEN, "seed": SEED, "rtol": RTOL,
                                           "atol": ATOL, "solver": "SDIRK4-Newton",
                                           "workers": WORKERS, "backend": "joblib loky (processes)",
                                           "threads_per_worker": 1}}
    scen = make_scenarios(N_SCEN, SEED)
    # warm-up of the main process (grid build, imports) excluded from the timings
    simulate(scen[0])
    timing = []
    results_by_w = {}
    for w in WORKERS:
        t0 = time.perf_counter()
        pids = Parallel(n_jobs=w, backend="loky")(delayed(warm)(i) for i in range(4 * w))
        t_start = time.perf_counter() - t0
        t0 = time.perf_counter()
        res = Parallel(n_jobs=w, backend="loky")(delayed(simulate)(s) for s in scen)
        Tw = time.perf_counter() - t0
        results_by_w[w] = res
        timing.append({"w": w, "mode": "in-process (joblib n_jobs=1)" if w == 1 else "loky warm pool",
                       "wall_s": Tw, "pool_startup_s": t_start,
                       "distinct_worker_pids_in_warmup": len(set(pids)),
                       "sum_solver_wall_s": float(sum(r["wall"] for r in res))})
        print(f"w={w}: {Tw:.1f} s  startup={t_start:.1f}s", flush=True)
    tdf = pd.DataFrame(timing)
    T1 = tdf[tdf.w == 1].wall_s.iloc[0]
    tdf["speedup"] = T1 / tdf.wall_s
    tdf["efficiency"] = tdf.speedup / tdf.w
    tdf.to_csv(RES / "e6_timing.csv", index=False)
    res_seq = results_by_w[1]
    # determinism check across w
    Lseq = np.array([r["L"] for r in res_seq])
    maxdiff = max(float(np.abs(np.array([r["L"] for r in results_by_w[w]]) - Lseq).max()) for w in WORKERS)
    out["timing"] = tdf.to_dict(orient="records")
    out["timing_note"] = "w=1: joblib runs n_jobs=1 sequentially in the main process (no pool); w>1: loky process pool, warmed before timing; speedup = T(w=1)/T(w)"
    out["max_abs_diff_L_across_w"] = maxdiff
    out["n_failed"] = int(sum(not r["ok"] for r in res_seq))

    # ---------------------------------------------------------------- risk tensor
    L = Lseq.reshape(-1, 3, 4)
    EL = L.mean(0)
    q = np.quantile(L, 0.95, axis=0)
    CVaR = np.zeros((3, 4))
    for i in range(3):
        for j in range(4):
            v = L[:, i, j]
            CVaR[i, j] = v[v >= q[i, j]].mean()
    total = L.sum(axis=(1, 2))
    out["E_L"] = EL.tolist()
    out["VaR_0.95"] = q.tolist()
    out["CVaR_0.95"] = CVaR.tolist()
    out["total_loss_stats"] = {"mean": float(total.mean()), "median": float(np.median(total)),
                               "p95": float(np.quantile(total, 0.95)), "max": float(total.max())}
    rows = []
    for k, (sc, r) in enumerate(zip(scen, res_seq)):
        rows.append({"id": sc["id"], "n_targets": len(sc["targets"]), "targets": sc["targets"],
                     "t0": sc["t0"], "tau_c": sc["tau_c"], "p0": sc["p0"],
                     "mean_intensity": float(sc["theta_bar"][sc["theta_bar"] > 0].mean()),
                     "total_loss": float(total[k]), "c_max": r["c_max"], "steps": r["steps"],
                     **{f"L_{c}{s}": float(L[k, i, j]) for i, c in enumerate(CRIT) for j, s in enumerate(SUB)}})
    sdf = pd.DataFrame(rows)
    sdf.to_csv(RES / "e6_scenarios.csv", index=False)

    # ---------------------------------------------------------------- asset criticality
    g, a = case39_base(CyberParams())
    na = a.na
    names_en, names_uk = [], []
    uk_kind = {"CC": "ЦК", "RTU": "ВТ", "GOV": "РТ", "AGG": "АН", "PLC": "ПЛК"}
    for i, kd in enumerate(a.kind):
        suffix = "" if a.bus[i] < 0 else f"-{a.bus[i] + 1}"
        names_en.append(kd + suffix)
        names_uk.append(uk_kind[kd] + suffix)
    X = np.zeros((N_SCEN, na))
    for k, sc in enumerate(scen):
        X[k, sc["targets"]] = 1.0
    ctrl = np.c_[sdf.p0.values, sdf.tau_c.values, sdf.t0.values / 3600.0]
    D = np.c_[np.ones(N_SCEN), X, ctrl]
    y = total

    def ols(D, y):
        beta, *_ = np.linalg.lstsq(D, y, rcond=None)
        return beta

    beta = ols(D, y)
    resid = y - D @ beta
    R2 = 1 - resid.var() / y.var()
    rng = np.random.default_rng(SEED + 1)
    B = 2000
    boot = np.zeros((B, D.shape[1]))
    for b in range(B):
        idx = rng.integers(0, N_SCEN, N_SCEN)
        boot[b] = ols(D[idx], y[idx])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    crit = pd.DataFrame({"asset": names_en, "asset_uk": names_uk, "kind": a.kind,
                         "coef": beta[1:na + 1], "ci_lo": lo[1:na + 1], "ci_hi": hi[1:na + 1],
                         "n_scenarios_targeted": X.sum(0).astype(int)})
    crit["ci_excludes_0"] = (crit.ci_lo > 0) | (crit.ci_hi < 0)
    crit = crit.sort_values("coef", ascending=False).reset_index(drop=True)
    crit["rank"] = np.arange(1, na + 1)
    crit.to_csv(RES / "e6_asset_criticality.csv", index=False)
    out["regression"] = {"R2": float(R2), "n": N_SCEN, "n_params": int(D.shape[1]),
                         "controls": ["p0", "tau_c", "t0_h"],
                         "control_coefs": beta[na + 1:].tolist(),
                         "control_ci_lo": lo[na + 1:].tolist(), "control_ci_hi": hi[na + 1:].tolist(),
                         "intercept": float(beta[0]), "bootstrap_resamples": B}
    out["asset_criticality_top10"] = crit.head(10).to_dict(orient="records")
    save_json(out, "e6_ensembles.json")
    print(tdf.to_string())
    print("E[L]\n", np.round(EL, 4), "\nCVaR\n", np.round(CVaR, 4), "\nR2", R2)
    print(crit.head(10).to_string())

    # ---------------------------------------------------------------- figures
    from e6_figures import make_figures
    make_figures()
    print("E6 done")
