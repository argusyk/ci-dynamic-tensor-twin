"""E3 Case study: IEEE 39-bus + dependent water subsystem, scenarios S0-S3,
p0 in {0.5, 0.7, 0.9} x adaptive defence {off, on}; 6 h horizon, SDIRK4-Newton (rtol 1e-6).

Outputs: results/e3_runs.csv (scalar metrics per run), results/e3_tensors.csv (L, t_rec and
stage means per criterion x subsystem), results/e3_case_study.json, results/e3_traj.npz,
figures/e3_resilience_curves_*, e3_stage_heatmaps_*, e3_frequency_compromise_*, e3_loss_overview_*
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src import solvers as S
from src.common import RES, save_json, env_info
from src.model import resilience_readouts
from src.plotting import CRIT, SUB
from src.scenarios import make_case39_model, breakpoints, T_HORIZON, T0, DUR

RTOL, ATOL = 1e-6, 1e-9
tg = np.arange(0.0, T_HORIZON + 1e-9, 5.0)
out = {"env": env_info(), "settings": {"rtol": RTOL, "atol": ATOL, "solver": "SDIRK4-Newton",
                                       "t0_s": T0, "duration_s": DUR, "horizon_s": T_HORIZON,
                                       "t_rec_threshold": 0.95,
                                       "t_rec_definition": "time from attack start t0 until s_ij stays >= 0.95 until the end of the horizon (NaN = not recovered within 6 h; 0 = never below 0.95)",
                                       "L_definition": "L_ij = (1/T) int_0^T (1 - s_ij) dt, T = 6 h",
                                       "stages": "before [0,t0), during [t0,t0+1800), after [t0+1800,T]"}}
runs, tens, traj = [], [], {}
for name in ("S0", "S1", "S2", "S3"):
    for p0 in (0.5, 0.7, 0.9):
        for adaptive in (False, True):
            m, x0 = make_case39_model(name, p0=p0, adaptive=adaptive)
            r = S.DIRK(S.sdirk4_hw(), m.f, m.jac, rtol=RTOL, atol=ATOL,
                       tstops=breakpoints(m.scen)).solve(0.0, x0, T_HORIZON)
            assert r.success, r.message
            Y = r.sol(tg)
            Sx = Y[:, m.os:]
            C = Y[:, m.oc:m.oal]
            Lt, stages, trec = resilience_readouts(tg, Sx, m.scen.t0, m.scen.dur)
            # COI frequency on the 5 s grid (Hermite) and its derivative at a 0.5 s grid in the
            # attack window (Hermite derivative via central differences of the interpolant)
            w = Y[:, m.ow:m.oxi]
            wcoi = w @ m.M / m.M.sum()
            tf = np.arange(0.0, T_HORIZON, 0.5)
            Wf = r.sol(tf)[:, m.ow:m.oxi] @ m.M / m.M.sum()
            fdev = Wf / (2 * np.pi)
            rocof = np.gradient(fdev, tf)
            # exact solver states for physical readouts
            outs = [m.outputs(t, y) for t, y in zip(r.ts, r.ys)]
            load = max(o["loading_max"] for o in outs)
            ang = max(o["max_angle_diff"] for o in outs)
            maxw = max(o["max_abs_w"] for o in outs) / (2 * np.pi)
            kinds = m.assets.kind
            cmax = {k: float(C[:, [i for i, kk in enumerate(kinds) if kk == k]].max())
                    for k in ("CC", "RTU", "GOV", "AGG", "PLC")}
            row = {"scenario": name, "p0": p0, "adaptive": adaptive,
                   "L_mean": float(Lt.mean()), "L_sum": float(Lt.sum()),
                   "min_s": float(Sx.min()),
                   "nadir_COI_Hz": float(fdev.min()), "max_abs_dev_COI_Hz": float(np.abs(fdev).max()),
                   "max_abs_gen_freq_dev_Hz": maxw,
                   "max_abs_RoCoF_COI_Hz_per_s": float(np.abs(rocof).max()),
                   "max_line_loading": load, "max_angle_diff_rad": ang,
                   "n_not_recovered": int(np.isnan(trec).sum()),
                   "t_rec_max_s": float(np.nanmax(trec)) if np.isfinite(trec).any() else np.nan,
                   "steps": r.stats["steps"], "wall_s": r.stats["wall"],
                   **{f"cmax_{k}": v for k, v in cmax.items()}}
            runs.append(row)
            for i, cr in enumerate(CRIT):
                for j, sb in enumerate(SUB):
                    tens.append({"scenario": name, "p0": p0, "adaptive": adaptive, "criterion": cr,
                                 "subsystem": sb, "L": float(Lt[i, j]), "t_rec_s": float(trec[i, j]),
                                 "S_before": float(stages[i, j, 0]), "S_during": float(stages[i, j, 1]),
                                 "S_after": float(stages[i, j, 2]), "min_s": float(Sx[:, 4 * i + j].min())})
            traj[f"{name}_p{p0}_ad{int(adaptive)}"] = {"S": Sx[::6].astype(np.float32),
                                                       "fdev": (wcoi / (2 * np.pi))[::6].astype(np.float32),
                                                       "C": C[::6].astype(np.float32)}
            print(f"{name} p0={p0} ad={adaptive}: L_mean={row['L_mean']:.4f} nadir={row['nadir_COI_Hz']:.4f} Hz "
                  f"RoCoF={row['max_abs_RoCoF_COI_Hz_per_s']:.2e} load={load:.3f} notrec={row['n_not_recovered']} "
                  f"steps={row['steps']} wall={row['wall_s']:.2f}", flush=True)

runs = pd.DataFrame(runs)
tens = pd.DataFrame(tens)
runs.to_csv(RES / "e3_runs.csv", index=False)
tens.to_csv(RES / "e3_tensors.csv", index=False)
np.savez_compressed(RES / "e3_traj.npz", t=tg[::6],
                    **{f"{k}__{kk}": vv for k, v in traj.items() for kk, vv in v.items()},
                    asset_kinds=np.array(m.assets.kind))
out["runs"] = runs.to_dict(orient="records")
# headline: S3, p0 = 0.7
sel = tens[(tens.scenario == "S3") & (tens.p0 == 0.7)]
out["S3_p0.7"] = {f"adaptive={ad}": {
    "L": sel[sel.adaptive == ad].pivot(index="criterion", columns="subsystem", values="L").loc[CRIT, SUB].values.tolist(),
    "t_rec_s": sel[sel.adaptive == ad].pivot(index="criterion", columns="subsystem", values="t_rec_s").loc[CRIT, SUB].values.tolist(),
    "S_stage_means[k=before,during,after]": [
        sel[sel.adaptive == ad].pivot(index="criterion", columns="subsystem", values=c).loc[CRIT, SUB].values.tolist()
        for c in ("S_before", "S_during", "S_after")]} for ad in (False, True)}
save_json(out, "e3_case_study.json")

# ------------------------------------------------------------------ figures
from e3_figures import make_figures  # noqa: E402  (same folder)

make_figures()
print(runs[["scenario", "p0", "adaptive", "L_mean", "nadir_COI_Hz", "max_abs_RoCoF_COI_Hz_per_s",
            "max_line_loading", "n_not_recovered", "t_rec_max_s"]].to_string())
print("E3 done")
