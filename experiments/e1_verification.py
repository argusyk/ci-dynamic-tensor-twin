"""E1 Verification: order conditions, stability, empirical convergence order, Jacobian check,
equilibrium drift (S0 for 6 h), spectrum at the equilibrium.

Outputs: results/e1_order_conditions.csv, results/e1_convergence.csv, results/e1_jacobian_check.csv,
         results/e1_verification.json, figures/e1_convergence_{en,uk}.png,
         figures/e1_stability_{en,uk}.png
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src import solvers as S
from src.common import RES, save_json, env_info, Timer
from src.grid import watts_strogatz_grid
from src.model import CyberParams, Model, Scenario, build_assets_synthetic
from src.scenarios import make_case39_model, breakpoints, T_HORIZON

out = {"env": env_info()}
TABS = {"SDIRK4": S.sdirk4_hw(), "ESDIRK2": S.esdirk2_trbdf2()}

# ------------------------------------------------------------------ 1. order conditions
rows = []
for name, tab in TABS.items():
    for which in ("b", "bhat"):
        for r in S.order_conditions(tab, which):
            rows.append({"method": name, "weights": which, **r})
oc = pd.DataFrame(rows)
oc.to_csv(RES / "e1_order_conditions.csv", index=False)
summary_oc = {}
for name, tab in TABS.items():
    d = {}
    for which in ("b", "bhat"):
        sub = oc[(oc.method == name) & (oc.weights == which)]
        order = 0
        for p in (1, 2, 3, 4):
            if (sub[sub.order == p].residual < 1e-13).all() and (sub[sub.order == 0].residual < 1e-13).all():
                order = p
            else:
                break
        d[f"order_{which}"] = order
        d[f"max_residual_up_to_claimed_{which}"] = float(
            sub[sub.order <= (tab.order if which == "b" else tab.emb_order)].residual.max())
    zs = -np.logspace(2, 12, 11)
    d["R_at_minus_1e2_1e12"] = np.abs(S.stability_function(tab, zs)).tolist()
    d["Rhat_at_minus_1e2_1e12"] = np.abs(S.stability_function(tab, zs, "bhat")).tolist()
    y = np.logspace(-3, 8, 2000)
    d["max_abs_R_on_imag_axis"] = float(np.abs(S.stability_function(tab, 1j * y)).max())
    # A-stability: poles of R in the right half plane? (DIRK: poles at 1/a_ii > 0, so check E-poly
    # via imaginary axis + check that all a_ii >= 0)
    A, b, bh, c = tab.arrays()
    d["diag_entries"] = np.diag(A).tolist()
    d["stage_order"] = S.stage_order(tab)
    d["stiffly_accurate"] = bool(np.allclose(A[-1], b))
    d["claimed_order"] = tab.order
    d["claimed_embedded_order"] = tab.emb_order
    d["verified"] = bool(d["order_b"] >= tab.order and d["order_bhat"] >= tab.emb_order)
    summary_oc[name] = d
out["tableaux"] = summary_oc
print("tableaux:", {k: (v["order_b"], v["order_bhat"], v["verified"]) for k, v in summary_oc.items()})

# ------------------------------------------------------------------ 2. empirical convergence
def pr_problem(lam):
    f = lambda t, y: np.array([lam * (y[0] - np.sin(t)) + np.cos(t)])
    J = lambda t, y: sp.csr_matrix(np.array([[lam]]))
    return f, J, np.array([0.0]), lambda t: np.sin(t)


def nonlin_problem():
    f = lambda t, y: y * np.cos(t)
    J = lambda t, y: sp.csr_matrix(np.array([[np.cos(t)]]))
    return f, J, np.array([1.0]), lambda t: np.exp(np.sin(t))


probs = {"pr_stiff": pr_problem(-1e4), "pr_nonstiff": pr_problem(-1.0), "nonlin": nonlin_problem()}
hs = 2.0 ** -np.arange(2, 12)
crow = []
for pname, (f, J, y0, ex) in probs.items():
    for mname, tab in TABS.items():
        for h in hs:
            d = S.DIRK(tab, f, J, rtol=1e-13, atol=1e-15, solver="newton", fixed_h=h, h0=h,
                       store=False)
            r = d.solve(0.0, y0, 1.0)
            err = abs(r.y[0] - ex(1.0))
            crow.append({"problem": pname, "method": mname, "h": h, "error": err,
                         "steps": r.stats["steps"]})
conv = pd.DataFrame(crow)
conv.to_csv(RES / "e1_convergence.csv", index=False)
orders = {}
for (pname, mname), g in conv.groupby(["problem", "method"]):
    g = g[g.error > 1e-11]   # exclude the round-off floor
    lh, le = np.log(g.h.values), np.log(g.error.values)
    slope_all = float(np.polyfit(lh, le, 1)[0])
    loc = np.diff(le) / np.diff(lh)
    orders[f"{pname}/{mname}"] = {"fitted_order": slope_all, "local_orders": loc.tolist(),
                                  "h_range": [float(g.h.min()), float(g.h.max())]}
out["convergence"] = orders
print("orders:", {k: round(v["fitted_order"], 2) for k, v in orders.items()})

# ------------------------------------------------------------------ 3. Jacobian check
jrows = []
rng = np.random.default_rng(1)


def jac_check(m, x, t, label):
    Ja = m.jac(t, x).toarray()
    Jf = m.jac_fd(t, x)
    diff = np.abs(Ja - Jf)
    big = np.abs(Jf) > 1e-6 * np.abs(Jf).max()
    rel_fro = np.linalg.norm(Ja - Jf) / np.linalg.norm(Jf)
    rel_entry = float((diff[big] / np.abs(Jf[big])).max())
    struct_extra = int(((np.abs(Jf) > 1e-6 * np.abs(Jf).max()) & (Ja == 0)).sum())
    jrows.append({"case": label, "n": m.n, "nnz_analytic": int(m.jac(t, x).nnz),
                  "rel_frobenius_error": rel_fro, "max_abs_error": float(diff.max()),
                  "max_rel_error_entries_gt_1e-6max": rel_entry,
                  "fd_entries_missing_in_analytic": struct_extra})


def random_state(m, x0):
    x = x0.copy()
    if m.physical:
        x[m.od:m.ow] += 0.05 * rng.standard_normal(m.nd)
        x[m.ow:m.oxi] = 0.2 * rng.standard_normal(m.ngs)
        x[m.oxi:m.oc] = 0.2 * rng.standard_normal(m.ngs)
    x[m.oc:m.oal] = rng.uniform(0.05, 0.9, m.na)
    x[m.oal:m.os] = rng.uniform(0.05, 0.9, m.na)
    x[m.os:] = rng.uniform(0.2, 0.98, 12)
    return x


for adaptive in (False, True):
    for k in range(3):
        m, x0 = make_case39_model("S3", p0=0.7, adaptive=adaptive)
        jac_check(m, random_state(m, x0), 600 + 900 * (k + 1) / 3,
                  f"case39 S3 adaptive={adaptive} #{k}")
m, x0 = make_case39_model("S3", p0=0.7, physical=False)
jac_check(m, random_state(m, x0), 1500.0, "cyber+resilience only")
g = watts_strogatz_grid(200, 4, seed=0)
cp = CyberParams()
a = build_assets_synthetic(g, cp)
tb = np.zeros(a.na); tb[a.idx("AGG")] = 1
ms = Model(g, a, Scenario("WS", tau_c=1.0, theta_bar=tb, p0=0.7), cp=cp)
xs = ms.equilibrium()
jac_check(ms, random_state(ms, xs), 1500.0, "WS N=200 k=4")
jdf = pd.DataFrame(jrows)
jdf.to_csv(RES / "e1_jacobian_check.csv", index=False)
out["jacobian_check"] = {"max_rel_frobenius_error": float(jdf.rel_frobenius_error.max()),
                         "max_rel_entry_error": float(jdf["max_rel_error_entries_gt_1e-6max"].max()),
                         "missing_entries": int(jdf.fd_entries_missing_in_analytic.sum())}
print(jdf)

# ------------------------------------------------------------------ 4. equilibrium + drift (S0, 6 h)
drift = {}
for adaptive in (False, True):
    m, x0 = make_case39_model("S0", p0=0.7, adaptive=adaptive)
    drift[f"equilibrium_residual_adaptive={adaptive}"] = float(np.abs(m.f(0.0, x0)).max())
    for meth in ("SDIRK4-Newton", "Radau"):
        if meth == "Radau":
            r = S.run_scipy("Radau", m.f, m.jac, 0.0, x0, T_HORIZON, 1e-8, 1e-10,
                            t_eval=np.linspace(0, T_HORIZON, 721))
            Y = r.ys
        else:
            r = S.DIRK(TABS["SDIRK4"], m.f, m.jac, rtol=1e-6, atol=1e-9).solve(0.0, x0, T_HORIZON)
            Y = r.ys
        dev = np.abs(Y - x0[None, :]).max()
        drift[f"{meth}_adaptive={adaptive}"] = {"max_abs_drift": float(dev),
                                                 "steps": int(r.stats.get("steps", 0)) if "steps" in r.stats else None,
                                                 "wall_s": r.stats["wall"]}
m, x0 = make_case39_model("S0", p0=0.7)
drift["equilibrium_info"] = m.eq_info
drift["model"] = m.describe()
out["equilibrium"] = drift
print(drift)

# ------------------------------------------------------------------ 5. spectrum at equilibrium
J = m.jac(0.0, x0).toarray()
ev = np.linalg.eigvals(J)
nz = ev[np.abs(ev) > 1e-10]
spec = {"n_zero_eigs (alpha states, eta=0)": int(np.sum(np.abs(ev) <= 1e-10)),
        "max_real_part": float(ev.real.max()),
        "max_real_part_nonzero": float(nz.real.max()),
        "largest_abs_real": float(np.abs(nz.real).max()),
        "smallest_abs_real_nonzero": float(np.abs(nz.real).min()),
        "stiffness_ratio": float(np.abs(nz.real).max() / np.abs(nz.real).min()),
        "electromech_modes_freq_Hz_range": [float(np.abs(nz.imag[nz.imag > 0.5]).min() / (2 * np.pi)),
                                            float(np.abs(nz.imag).max() / (2 * np.pi))],
        "least_damped_oscillatory_decay_rate": float(-nz.real[np.abs(nz.imag) > 0.5].max())}
out["spectrum_equilibrium"] = spec
np.save(RES / "e1_eigs_equilibrium.npy", ev)
print(spec)

save_json(out, "e1_verification.json")

from e1_figures import make_figures  # noqa: E402  (same folder)

make_figures()
print("E1 done")
