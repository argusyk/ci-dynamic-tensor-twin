"""E4 Solver efficiency on case39 S3 (p0 = 0.7, adaptive off), 6 h horizon.

Methods: RK45, DOP853, scipy BDF, scipy Radau (analytic sparse Jacobian), SDIRK4-Newton,
SDIRK4-JFNK(ILU), SDIRK4-JFNK(no prec), ESDIRK2-Newton, ESDIRK2-JFNK(ILU), SDIRK4-FixedPoint;
rtol in {1e-3, 1e-5}, atol = 1e-3 * rtol. Wall-time cap 60 s per run (DNF recorded with the
simulated time reached; 'projected_wall_s' = wall * T / t_reached is a linear PROJECTION).
Reference: scipy Radau rtol 1e-10, atol 1e-12. Successful runs < 20 s are repeated 3x (median).
Also: stiffness ratio from the Jacobian spectrum at the equilibrium and at peak attack;
ablations (JFNK finite-difference step, FSAL for the explicit ESDIRK stage).
Timings are only meaningful on an otherwise idle machine (on the shared development machine this
script was run under the optional cpu_guard wrapper in exclusive mode, see README).
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import scipy.sparse.linalg as spla

from src import solvers as S
from src.common import RES, save_json, env_info
from src.plotting import save_both, COLORS
from src.scenarios import make_case39_model, breakpoints, T_HORIZON

CAP = float(os.environ.get("E4_CAP", 60))
REPEATS = 3
m, x0 = make_case39_model("S3", p0=0.7, adaptive=False)
stops = breakpoints(m.scen)
tg = np.linspace(0.0, T_HORIZON, 361)
out = {"env": env_info(), "settings": {"scenario": "S3", "p0": 0.7, "horizon_s": T_HORIZON,
                                       "wall_cap_s": CAP, "repeats": REPEATS,
                                       "atol": "1e-3*rtol", "n_states": m.n,
                                       "error_grid": "361 points, every 60 s"}}

# ------------------------------------------------------------------ reference
ref = S.run_scipy("Radau", m.f, m.jac, 0.0, x0, T_HORIZON, 1e-10, 1e-12, t_eval=tg, tstops=stops)
assert ref.success
ref_check = S.run_scipy("Radau", m.f, m.jac, 0.0, x0, T_HORIZON, 1e-9, 1e-11, t_eval=tg, tstops=stops)
out["reference"] = {"method": "Radau rtol=1e-10 atol=1e-12", "wall_s": ref.stats["wall"],
                    "nfev": ref.stats["nfev"],
                    "self_check_vs_rtol1e-9_maxerr_S": float(np.abs(ref.ys[:, m.os:] - ref_check.ys[:, m.os:]).max())}
print("reference", out["reference"], flush=True)

METHODS = ["RK45", "DOP853", "BDF", "Radau", "SDIRK4-Newton", "SDIRK4-JFNK(ILU)",
           "SDIRK4-JFNK(noprec)", "ESDIRK2-Newton", "ESDIRK2-JFNK(ILU)", "SDIRK4-FixedPoint"]


def run(meth, rtol, cap=CAP, **kw):
    atol = 1e-3 * rtol
    if meth in ("RK45", "DOP853", "BDF", "Radau"):
        r = S.run_scipy(meth, m.f, m.jac, 0.0, x0, T_HORIZON, rtol, atol, max_wall=cap, t_eval=tg,
                        tstops=stops)
        Y = r.ys if r.success else None
    else:
        tab = S.sdirk4_hw() if meth.startswith("SDIRK4") else S.esdirk2_trbdf2()
        sol = {"Newton": "newton", "JFNK(ILU)": "jfnk", "JFNK(noprec)": "jfnk-noprec",
               "FixedPoint": "fixedpoint"}[meth.split("-", 1)[1]]
        r = S.DIRK(tab, m.f, m.jac, rtol=rtol, atol=atol, solver=sol, tstops=stops, max_wall=cap,
                   **kw).solve(0.0, x0, T_HORIZON)
        Y = r.sol(tg) if r.success else None
    st = r.stats
    row = {"method": meth, "rtol": rtol, "success": r.success, "message": r.message,
           "t_reached_s": float(st["t_reached"]), "wall_s": st["wall"],
           "steps": st.get("steps", np.nan), "accepted": st.get("accepted", np.nan),
           "rej_err": st.get("rej_err", np.nan), "rej_conv": st.get("rej_conv", np.nan),
           "nfev": st["nfev"], "njev": st["njev"], "nlu": st.get("nlu", np.nan),
           "nilu": st.get("nilu", np.nan), "gmres_its": st.get("gmres_its", np.nan),
           "newton_its": st.get("newton_its", np.nan), "gmres_fail": st.get("gmres_fail", np.nan),
           "ilu_escalations": st.get("ilu_escalations", 0), "nnz_LU_max": st.get("nnz_LU_max", np.nan),
           "nnz_ILU_max": st.get("nnz_ILU_max", np.nan), "nnz_J_max": st.get("nnz_J_max", np.nan)}
    if r.success:
        row["err_S_max"] = float(np.abs(Y[:, m.os:] - ref.ys[:, m.os:]).max())
        row["err_final_max_abs"] = float(np.abs(r.y - ref.y).max())
        row["err_state_max_scaled"] = float((np.abs(Y - ref.ys) / (1e-6 + np.abs(ref.ys))).max())
        row["real_time_factor"] = T_HORIZON / st["wall"]
        row["projected_wall_s"] = st["wall"]
    else:
        row["err_S_max"] = np.nan
        row["err_final_max_abs"] = np.nan
        row["err_state_max_scaled"] = np.nan
        row["real_time_factor"] = np.nan
        tr = max(float(st["t_reached"]), 1e-9)
        row["projected_wall_s"] = st["wall"] * T_HORIZON / tr   # PROJECTION (linear in t)
    return row


rows = []
for rtol in (1e-3, 1e-5):
    for meth in METHODS:
        row = run(meth, rtol)
        walls = [row["wall_s"]]
        if row["success"] and row["wall_s"] < 20:
            for _ in range(REPEATS - 1):
                walls.append(run(meth, rtol)["wall_s"])
        row["wall_s_runs"] = walls
        row["wall_s"] = float(np.median(walls))
        if row["success"]:
            row["real_time_factor"] = T_HORIZON / row["wall_s"]
        rows.append(row)
        print(f"{meth:22s} rtol={rtol:g} ok={row['success']} wall={row['wall_s']:.3f} "
              f"t={row['t_reached_s']:.1f} steps={row['steps']} nfev={row['nfev']} nlu={row['nlu']} "
              f"gm={row['gmres_its']} errS={row['err_S_max']:.2e}", flush=True)
df = pd.DataFrame(rows)
df.to_csv(RES / "e4_solver_efficiency.csv", index=False)

# ------------------------------------------------------------------ ablations
abl = []
for ef in (1.0, 10.0, 100.0, 1000.0):
    for rtol in (1e-3, 1e-5):
        r = run("SDIRK4-JFNK(ILU)", rtol, jv_eps_factor=ef)
        abl.append({"ablation": "JFNK FD step factor", "value": ef, **r})
for fsal in (True, False):
    for meth in ("ESDIRK2-JFNK(ILU)", "ESDIRK2-Newton", "SDIRK4-JFNK(ILU)"):
        r = run(meth, 1e-3, fsal=fsal)
        abl.append({"ablation": "FSAL (solved last-stage derivative)", "value": fsal, **r})
adf = pd.DataFrame(abl)
adf.to_csv(RES / "e4_ablations.csv", index=False)
print(adf[["ablation", "value", "method", "rtol", "success", "wall_s", "steps", "rej_conv", "gmres_its",
           "err_S_max"]].to_string(), flush=True)

# ------------------------------------------------------------------ stiffness
def spectrum(t, x):
    J = m.jac(t, x)
    ev = np.linalg.eigvals(J.toarray())
    nz = ev[np.abs(ev) > 1e-10]
    # sparse cross-check on J without the alpha block (eta = 0: alpha rows are zero, so the
    # spectrum of J = spectrum of the reduced matrix + 27 zeros)
    keep = np.r_[np.arange(0, m.oal), np.arange(m.os, m.n)]
    Jr = J[keep][:, keep].tocsc()
    lm = spla.eigs(Jr, k=3, which="LM", return_eigenvectors=False)
    try:
        sm = spla.eigs(Jr, k=6, sigma=0.0, which="LM", return_eigenvectors=False)
        sm_val = float(np.abs(sm.real).min())
    except Exception as e:
        sm_val = None
    return ev, {"max_abs_re_dense": float(np.abs(nz.real).max()),
                "min_abs_re_nonzero_dense": float(np.abs(nz.real).min()),
                "stiffness_ratio_dense": float(np.abs(nz.real).max() / np.abs(nz.real).min()),
                "max_abs_re_eigs_LM": float(np.abs(lm.real).max()),
                "min_abs_re_eigs_shift_invert": sm_val,
                "n_zero_eigs": int(np.sum(np.abs(ev) <= 1e-10)),
                "max_re_nonzero": float(nz.real.max())}


t_peak = m.scen.t0 + m.scen.dur
y_peak = ref.ys[np.argmin(np.abs(tg - t_peak))]
ev0, s0 = spectrum(0.0, x0)
ev1, s1 = spectrum(t_peak, y_peak)
out["stiffness"] = {"equilibrium": s0, f"peak_attack_t={t_peak}": s1}
np.savez(RES / "e4_spectra.npz", eq=ev0, peak=ev1)
print(out["stiffness"], flush=True)
out["results"] = df.to_dict(orient="records")
out["ablations"] = adf.to_dict(orient="records")
save_json(out, "e4_solver_efficiency.json")


# ------------------------------------------------------------------ figures
from e4_figures import make_figures  # noqa: E402  (same folder)

make_figures(df, ev0, ev1, CAP)
print("E4 done")
