"""E2 Static vs dynamic protection monotonicity.

(a) O2 example magnitudes: original RS = R T V P vs corrected RS = R T V (1-P).
(b) Dynamic model, scenario S3: resilience loss L vs baseline protection p0 in {0.30, ..., 0.95}
    (adaptive defence off / on).
(c) Monte Carlo: N_PAIRS random parameter draws; for each draw two protection vectors P1 >= P2
    (element-wise); count violations of s1(t) >= s2(t) (tol 1e-6) and of c1(t) <= c2(t) for
      cr0   cyber+resilience subsystem, exogenous protection (eta = 0)  -> theory: 0 violations
      full0 full coupled model (with swing-equation grid), eta = 0
      cr_ad cyber+resilience with adaptive defence (eta > 0, protection endogenous)
      full_ad full coupled model with adaptive defence

Usage: e2_monotonicity.py [n_pairs] [n_jobs]
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src import solvers as S
from src.common import RES, save_json, env_info
from src.model import CyberParams, ResParams, resilience_readouts
from src.scenarios import make_case39_model, breakpoints, case39_base, T_HORIZON

N_PAIRS = int(sys.argv[1]) if len(sys.argv) > 1 else 500
N_JOBS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
SEED = 20261211
TOL_VIOL = 1e-6
MC_HORIZON = 4 * 3600.0
MC_RTOL, MC_ATOL = 1e-7, 1e-10
out = {"env": env_info(), "settings": {"n_pairs": N_PAIRS, "seed": SEED, "tol_violation": TOL_VIOL,
                                       "mc_horizon_s": MC_HORIZON, "mc_rtol": MC_RTOL,
                                       "mc_atol": MC_ATOL, "solver": "SDIRK4-Newton"}}

# ------------------------------------------------------------------ (a) static
R, V = 1.0, 0.85
rows = []
for label, T, P in [("before attack (T=0.9, P=0.95)", 0.9, 0.95), ("threat up only (T=1.0, P=0.95)", 1.0, 0.95),
                    ("protection down only (T=0.9, P=0.7)", 0.9, 0.7), ("attack (T=1.0, P=0.7)", 1.0, 0.7)]:
    rows.append({"case": label, "R": R, "T": T, "V": V, "P": P, "RS_original_RTVP": R * T * V * P,
                 "RS_corrected_RTV(1-P)": R * T * V * (1 - P)})
st = pd.DataFrame(rows)
st.to_csv(RES / "e2_static.csv", index=False)
out["static"] = rows
print(st.to_string())

# ------------------------------------------------------------------ (b) dynamic L vs p0 (S3)
p_grid = np.round(np.arange(0.30, 0.951, 0.05), 2)
tg = np.linspace(0, T_HORIZON, 4321)
drows = []
for adaptive in (False, True):
    for p0 in p_grid:
        m, x0 = make_case39_model("S3", p0=float(p0), adaptive=adaptive)
        r = S.DIRK(S.sdirk4_hw(), m.f, m.jac, rtol=1e-6, atol=1e-9,
                   tstops=breakpoints(m.scen)).solve(0.0, x0, T_HORIZON)
        Y = r.sol(tg)
        Ls, stages, trec = resilience_readouts(tg, Y[:, m.os:], m.scen.t0, m.scen.dur)
        C = Y[:, m.oc:m.oal]
        d = {"adaptive": adaptive, "p0": float(p0), "L_mean": float(Ls.mean()),
             "c_max": float(C.max()), "c_end_max": float(C[-1].max()),
             "n_not_recovered": int(np.isnan(trec).sum())}
        for i, cr in enumerate(["F", "D", "Rc"]):
            d[f"L_{cr}"] = float(Ls[i].mean())
            for j, sb in enumerate(["G", "T", "C", "W"]):
                d[f"L_{cr}{sb}"] = float(Ls[i, j])
        drows.append(d)
dyn = pd.DataFrame(drows)
dyn.to_csv(RES / "e2_dynamic_protection.csv", index=False)
# monotonicity check of L in p0 per entry
mono = {}
for adaptive in (False, True):
    g = dyn[dyn.adaptive == adaptive].sort_values("p0")
    cols = [c for c in g.columns if c.startswith("L_")]
    diffs = np.diff(g[cols].values, axis=0)
    mono[f"adaptive={adaptive}"] = {"max_increase_of_L_with_p0": float(diffs.max()),
                                    "all_nonincreasing(tol1e-9)": bool((diffs <= 1e-9).all())}
cp0 = CyberParams()
g_, a_ = case39_base(cp0)
beta = cp0.tau_m * a_.vuln
B = np.diag(beta) @ a_.A.toarray()
Lam = float(np.max(np.linalg.eigvals(B).real))
p_c = Lam / (Lam + cp0.gamma)
out["dynamic"] = {"monotonicity": mono, "epidemic_threshold_p_c": p_c,
                  "lambda_max_diag(beta)A": Lam, "rows": drows}
print(dyn[["adaptive", "p0", "L_mean", "L_F", "L_D", "L_Rc", "c_end_max", "n_not_recovered"]].to_string())
print(mono, "p_c", p_c)

# ------------------------------------------------------------------ (c) Monte Carlo
def draw_params(rng, na):
    u = lambda a, b: float(rng.uniform(a, b))
    vb = {k: v * u(0.7, 1.3) for k, v in CyberParams().vuln.items()}
    vb = {k: min(v, 1.0) for k, v in vb.items()}
    cp = CyberParams(tau_m=u(0.01, 0.04), vuln=vb, gamma=u(4e-3, 1.6e-2), a_star=u(0.02, 0.1),
                     a_ring=u(0.05, 0.2), lam_laa=u(0.1, 0.5), beta_fdi=u(1.0, 5.0),
                     eta_on=1.0 / u(60, 600), c_th=u(0.1, 0.3))
    r0 = ResParams()
    sc = lambda v: v * u(0.5, 2.0)
    rp = ResParams(V=(u(0.1, 0.4), u(0.6, 1.0)), kV=sc(r0.kV), kD=sc(r0.kD), kF=sc(r0.kF),
                   kT=sc(r0.kT), kL=sc(r0.kL), kW=sc(r0.kW),
                   kappa=(r0.kappa[0] * u(0.5, 1.5), r0.kappa[1] * u(0.5, 1.5)),
                   rho=tuple(tuple(v * u(0.5, 2.0) for v in row) for row in r0.rho),
                   mu=tuple(v * u(0.5, 2.0) for v in r0.mu), rho_Rc=sc(r0.rho_Rc))
    k = int(rng.integers(2, 9))
    tgt = rng.choice(np.arange(1, na), size=k, replace=False)
    tb = np.zeros(na)
    tb[tgt] = rng.uniform(0.5, 1.0, size=k)
    scen = {"theta_bar": tb, "tau_c": u(0.5, 1.0), "t0": u(300, 1200), "dur": u(900, 2700)}
    p2 = rng.uniform(0.3, 0.9, size=na)
    p1 = np.minimum(p2 + rng.uniform(0.0, 0.15, size=na), 0.97)
    return cp, rp, scen, p1, p2


VARIANTS = {"cr0": (False, False), "full0": (True, False), "cr_ad": (False, True), "full_ad": (True, True)}


def mc_pair(k):
    import os
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    rng = np.random.default_rng([SEED, k])
    _, a = case39_base(CyberParams())
    cp, rp, scen, p1, p2 = draw_params(rng, a.na)
    tq = np.arange(0.0, MC_HORIZON + 1e-9, 30.0)
    res = {"pair": k, "n_targets": int((scen["theta_bar"] > 0).sum()),
           "mean_dp": float(np.mean(p1 - p2))}
    for vname, (phys, adaptive) in VARIANTS.items():
        traj = []
        t0 = time.perf_counter()
        ok = True
        for P in (p1, p2):
            m, x0 = make_case39_model("MC", p0=P, adaptive=adaptive, cp=cp, rp=rp, physical=phys,
                                      theta_bar=scen["theta_bar"], tau_c=scen["tau_c"],
                                      t0=scen["t0"], dur=scen["dur"])
            r = S.DIRK(S.sdirk4_hw(), m.f, m.jac, rtol=MC_RTOL, atol=MC_ATOL,
                       tstops=breakpoints(m.scen), max_wall=120).solve(0.0, x0, MC_HORIZON)
            ok = ok and r.success
            Y = r.sol(tq)
            traj.append((Y[:, m.os:], Y[:, m.oc:m.oal]))
        dS = traj[0][0] - traj[1][0]
        dC = traj[1][1] - traj[0][1]
        res[f"{vname}_ok"] = ok
        res[f"{vname}_min_dS"] = float(dS.min())
        res[f"{vname}_min_dC"] = float(dC.min())
        res[f"{vname}_max_dS"] = float(dS.max())
        res[f"{vname}_mean_dS"] = float(dS.mean())
        res[f"{vname}_wall"] = time.perf_counter() - t0
    return res


t_mc = time.perf_counter()
mc = Parallel(n_jobs=N_JOBS, backend="loky", verbose=0)(delayed(mc_pair)(k) for k in range(N_PAIRS))
t_mc = time.perf_counter() - t_mc
mcdf = pd.DataFrame(mc)
mcdf.to_csv(RES / "e2_montecarlo.csv", index=False)
msum = {}
for v in VARIANTS:
    msum[v] = {"n_pairs": int(len(mcdf)), "n_solver_fail": int((~mcdf[f"{v}_ok"]).sum()),
               "violations_s(min dS < -1e-6)": int((mcdf[f"{v}_min_dS"] < -TOL_VIOL).sum()),
               "violations_c(min dC < -1e-6)": int((mcdf[f"{v}_min_dC"] < -TOL_VIOL).sum()),
               "worst_min_dS": float(mcdf[f"{v}_min_dS"].min()),
               "median_min_dS": float(mcdf[f"{v}_min_dS"].median()),
               "worst_min_dC": float(mcdf[f"{v}_min_dC"].min()),
               "median_max_dS": float(mcdf[f"{v}_max_dS"].median())}
out["montecarlo"] = msum
out["montecarlo_wall_s"] = t_mc
out["montecarlo_n_jobs"] = N_JOBS
print(pd.DataFrame(msum).T.to_string())

save_json(out, "e2_monotonicity.json")

from e2_figures import make_figures  # noqa: E402  (same folder)

make_figures()
print("E2 done, MC wall", t_mc)
