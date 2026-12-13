"""E5 analysis: tables, Newton<->JFNK switching rule (decision stump + logistic regression on cheap
features), leave-one-config-out (LOO) accuracy and regret vs the oracle, figures.
Reads results/e5_runs.jsonl (produced by e5_scalability.py). Not timing-critical.

Effective time per (config, method): wall time if the run finished; otherwise a step-based
PROJECTION (see project(); labelled as projection) - used only for regret. Unpreconditioned JFNK
and the scipy baselines (BDF, Radau with the analytic sparse Jacobian) are never projected
(t_eff = inf if unfinished; reported as DNF with the simulated time reached).
The Newton-vs-JFNK label of a configuration is 'certain' when at least one of the two finished
(both have the same wall cap, so a finished run beats a DNF one); configurations where neither
finished are excluded from the rule fit and reported separately.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.common import RES, save_json
from src.plotting import save_both, COLORS
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

T_END = 3600.0
runs = [json.loads(l) for l in (RES / os.environ.get("E5_OUT", "e5_runs.jsonl")).read_text(encoding="utf-8").splitlines() if l.strip()]
df = pd.DataFrame(runs)
df["finished"] = df.status == "ok"
# PROJECTION for unfinished runs: wall per accepted step x number of accepted steps needed, taken
# from a finished run of the same (N, k) (same tableau and tolerance -> nearly the same step
# sequence), else the median over all finished runs. Runs killed for memory get t_eff = inf.
med_steps = df[df.finished].accepted.median()
ref_steps = df[df.finished].groupby(["N", "k"]).accepted.median()


def project(r):
    if r.finished:
        return r.wall_s
    if r.status != "DNF-time" or not (r.get("accepted", 0) > 0):
        return np.inf
    if r.method == "jfnk-noprec" or r.method.startswith("scipy-"):
        # not projected (noprec crosses the quiet pre-attack phase quickly and then stalls;
        # scipy step sequences differ from SDIRK4's, so the step-based projection does not apply)
        return np.inf
    need = ref_steps.get((r.N, r.k), med_steps)
    return r.wall_s * max(need, r.accepted) / r.accepted


df["t_eff_s"] = df.apply(project, axis=1)
df["t_eff_is_projection"] = ~df.finished
df["t_eff_censored_lower_bound_s"] = df.wall_s  # unfinished: at least the cap
df.to_csv(RES / "e5_runs.csv", index=False)

cfg = df.groupby(["N", "k"])[["n", "nnz_J", "nnz_per_row", "est_fill_rcm"]].first().reset_index()
ALL_METHODS = [m for m in ("newton", "jfnk", "jfnk-noprec", "scipy-BDF", "scipy-Radau") if m in set(df.method)]
for meth in ALL_METHODS:
    sub = df[df.method == meth].set_index(["N", "k"])
    for col in ("t_eff_s", "finished", "wall_s", "t_reached", "fill_LU", "fill_ILU", "gmres_its",
                "peak_wset_MB", "peak_minus_base_MB", "nlu", "nilu", "steps"):
        if col in sub:
            cfg[f"{meth}_{col}"] = [sub.loc[(N, k), col] if (N, k) in sub.index else np.nan
                                    for N, k in zip(cfg.N, cfg.k)]
cfg = cfg.sort_values(["N", "k"]).reset_index(drop=True)
meths = ["newton", "jfnk", "jfnk-noprec"]
T = cfg[[f"{m}_t_eff_s" for m in meths]].values.astype(float)
T = np.where(np.isfinite(T), T, np.inf)
cfg["oracle"] = [meths[int(np.argmin(t))] if np.isfinite(t).any() else "none" for t in T]
# measured comparison with the external baselines (finished runs only, no projections)
def _measured(meth):
    if f"{meth}_finished" not in cfg:
        return np.full(len(cfg), np.nan)
    w = cfg[f"{meth}_wall_s"].values.astype(float)
    return np.where(cfg[f"{meth}_finished"].eq(True).values, w, np.nan)
own = np.c_[_measured("newton"), _measured("jfnk")]
ext = np.c_[_measured("scipy-BDF"), _measured("scipy-Radau")]
has_ext = np.zeros(len(cfg), bool)
for meth in ("scipy-BDF", "scipy-Radau"):
    if f"{meth}_wall_s" in cfg:
        has_ext |= cfg[f"{meth}_wall_s"].notna().values
cfg["ext_run"] = has_ext
cfg["best_own_s"] = np.nanmin(np.where(np.isnan(own), np.inf, own), axis=1)
cfg["best_own"] = [("newton", "jfnk")[int(np.argmin(np.where(np.isnan(o), np.inf, o)))] if np.isfinite(
    np.where(np.isnan(o), np.inf, o)).any() else "none" for o in own]
cfg["best_scipy_s"] = np.nanmin(np.where(np.isnan(ext), np.inf, ext), axis=1)
cfg["best_scipy"] = [("scipy-BDF", "scipy-Radau")[int(np.argmin(np.where(np.isnan(e), np.inf, e)))] if np.isfinite(
    np.where(np.isnan(e), np.inf, e)).any() else ("all DNF" if h else "not run") for e, h in zip(ext, has_ext)]
# ratio best scipy / best own; if all scipy runs hit the cap, the ratio is a lower bound (cap / best own)
cap_ext = 90.0
cfg["scipy_over_own"] = np.where(np.isfinite(cfg.best_scipy_s), cfg.best_scipy_s / cfg.best_own_s,
                                 np.where(cfg.ext_run, cap_ext / cfg.best_own_s, np.nan))
cfg["scipy_over_own_is_lower_bound"] = cfg.ext_run & ~np.isfinite(cfg.best_scipy_s)
cfg.loc[~np.isfinite(cfg.best_own_s), "scipy_over_own"] = np.nan   # both own methods DNF: no ratio
cfg["best_own_s"] = cfg.best_own_s.where(np.isfinite(cfg.best_own_s))
cfg["best_scipy_s"] = cfg.best_scipy_s.where(np.isfinite(cfg.best_scipy_s))
cfg["label_certain"] = (cfg.newton_finished.eq(True)
                        | cfg.jfnk_finished.eq(True))
cfg.to_csv(RES / "e5_configs.csv", index=False)
print(cfg[["N", "k", "n", "nnz_per_row", "est_fill_rcm", "newton_t_eff_s", "newton_finished",
           "jfnk_t_eff_s", "jfnk_finished", "jfnk-noprec_t_eff_s", "newton_fill_LU", "jfnk_fill_ILU",
           "jfnk_gmres_its", "oracle", "label_certain"]].to_string())
print(cfg[["N", "k", "n", "best_own", "best_own_s", "best_scipy", "best_scipy_s", "scipy_over_own",
           "scipy_over_own_is_lower_bound"]].to_string())

# ------------------------------------------------------------------ switching rule
cand = ["newton", "jfnk"]
cert = cfg.label_certain.values
excluded = cfg[~cert][["N", "k"]].to_dict(orient="records")
Tb_all = cfg[[f"{m}_t_eff_s" for m in cand]].values.astype(float)
Tb_all = np.where(np.isfinite(Tb_all), Tb_all, np.inf)
yb_all = (np.argmin(Tb_all, axis=1) == 1).astype(int)        # 1 = JFNK(ILU) faster than Newton
F_all = np.c_[np.log10(cfg.n), np.log10(cfg.nnz_per_row), np.log10(cfg.est_fill_rcm),
              np.log10(cfg.n * cfg.est_fill_rcm)]
Tb, yb, F = Tb_all[cert], yb_all[cert], F_all[cert]
fnames = ["log10 n", "log10 nnz(J)/n", "log10 est_fill_rcm", "log10 (n * est_fill_rcm)"]


def fit_stump(F, y, T):
    best = None
    for f in range(F.shape[1]):
        xs = np.unique(F[:, f])
        thr = (xs[:-1] + xs[1:]) / 2 if len(xs) > 1 else xs
        for t in np.r_[thr, xs.min() - 1, xs.max() + 1]:
            for sgn in (1, -1):
                pred = (sgn * (F[:, f] - t) > 0).astype(int)
                err = np.mean(pred != y)
                reg = np.mean(T[np.arange(len(y)), pred] / T.min(1) - 1)
                key = (err, reg)
                if best is None or key < best[0]:
                    best = (key, f, t, sgn)
    return best[1], best[2], best[3]


def pred_stump(model, F):
    f, t, sgn = model
    return (sgn * (F[:, f] - t) > 0).astype(int)


def fit_logit(F, y, lam=1e-2):
    mu, sd = F.mean(0), F.std(0) + 1e-12
    Z = (F - mu) / sd
    X = np.c_[np.ones(len(Z)), Z]

    def nll(w):
        z = X @ w
        return np.sum(np.logaddexp(0, z) - y * z) + lam * np.sum(w[1:] ** 2)

    w = minimize(nll, np.zeros(X.shape[1]), method="BFGS").x
    return (w, mu, sd)


def pred_logit(model, F):
    w, mu, sd = model
    X = np.c_[np.ones(len(F)), (F - mu) / sd]
    return (X @ w > 0).astype(int)


rule = {"n_configs_used": int(cert.sum()), "excluded_both_dnf": excluded}
if len(set(yb)) < 2:
    rule["note"] = f"oracle is the same method ({cand[yb[0]]}) for every configuration; no rule to fit"
models = {
    "stump(all features)": (lambda F_, y_, T_: fit_stump(F_, y_, T_), pred_stump, slice(None)),
    "stump(log10 n, log10 nnz/n)": (lambda F_, y_, T_: fit_stump(F_, y_, T_), pred_stump, slice(0, 2)),
    "logistic(all features)": (lambda F_, y_, T_: fit_logit(F_, y_), pred_logit, slice(None)),
}
res_rules = {}
for name, (fit, pred, cols) in models.items():
    Fm = F[:, cols]
    loo_pred = np.zeros(len(yb), int)
    for i in range(len(yb)):
        tr = np.arange(len(yb)) != i
        if len(set(yb[tr])) < 2:
            loo_pred[i] = yb[tr][0]
        else:
            mdl = fit(Fm[tr], yb[tr], Tb[tr])
            loo_pred[i] = pred(mdl, Fm[i:i + 1])[0]
    reg = Tb[np.arange(len(yb)), loo_pred] / Tb.min(1) - 1
    reg = np.where(np.isfinite(reg), reg, np.nan)
    full_model = fit(Fm, yb, Tb) if len(set(yb)) > 1 else None
    desc = None
    if full_model is not None and name.startswith("stump"):
        f, t, sgn = full_model
        fn = [fnames[c] for c in range(F.shape[1])][cols][f]
        desc = f"choose JFNK(ILU) if {fn} {'>' if sgn > 0 else '<'} {t:.3f}, else Newton"
    elif full_model is not None:
        w, mu, sd = full_model
        desc = {"weights(standardised, first=intercept)": w.tolist(), "feature_mean": mu.tolist(),
                "feature_sd": sd.tolist(), "features": [fnames[c] for c in range(F.shape[1])][cols]}
    res_rules[name] = {"loo_accuracy": float(np.mean(loo_pred == yb)),
                       "loo_regret_mean": float(np.nanmean(reg)), "loo_regret_median": float(np.nanmedian(reg)),
                       "loo_regret_max": float(np.nanmax(reg)), "rule_fitted_on_all": desc,
                       "loo_predictions": ["jfnk" if p else "newton" for p in loo_pred]}
for name, choice in (("always Newton", 0), ("always JFNK(ILU)", 1)):
    reg = Tb[:, choice] / Tb.min(1) - 1
    reg = np.where(np.isfinite(reg), reg, np.nan)
    res_rules[name] = {"accuracy": float(np.mean(yb == choice)), "regret_mean": float(np.nanmean(reg)),
                       "regret_median": float(np.nanmedian(reg)), "regret_max": float(np.nanmax(reg))}
rule["configs_used"] = cfg[cert][["N", "k"]].to_dict(orient="records")
rule["binary_newton_vs_jfnk_labels"] = ["jfnk" if v else "newton" for v in yb]
rule["three_way_oracle"] = cfg.oracle.tolist()
rule["models"] = res_rules
rule["regret_definition"] = ("t_eff(chosen)/t_eff(best of Newton, JFNK(ILU)) - 1; t_eff of an unfinished "
                             "run is a linear step-based projection (PROJECTION, not a measurement)")
print(json.dumps(res_rules, indent=1))
save_json({"configs": cfg.to_dict(orient="records"), "rule": rule}, "e5_switching_rule.json")

# ------------------------------------------------------------------ figures
Ns = sorted(cfg.N.unique())
Ks = sorted(cfg.k.unique())
labels = {"newton": "newton", "jfnk": "jfnk", "jfnk-noprec": "jfnk_np"}


def draw_wall(fig, lang, Lb):
    from matplotlib.lines import Line2D
    axs = fig.subplots(1, len(Ks), sharey=True)
    style = {"newton": (COLORS[0], "o"), "jfnk": (COLORS[1], "^"), "jfnk-noprec": (COLORS[2], "x"),
             "scipy-BDF": (COLORS[3], "s"), "scipy-Radau": (COLORS[4], "D")}
    names = {"newton": Lb["newton"], "jfnk": Lb["jfnk"],
             "jfnk-noprec": Lb["jfnk_np"] + (", не завершено" if lang == "uk" else ", DNF"),
             "scipy-BDF": "scipy BDF" + (" (розріджена J)" if lang == "uk" else " (sparse J)"),
             "scipy-Radau": "scipy Radau" + (" (розріджена J)" if lang == "uk" else " (sparse J)")}
    for ax, k in zip(np.atleast_1d(axs), Ks):
        ax.axhline(90.0, color="0.5", ls=":", lw=0.8)
        for meth in ALL_METHODS:
            col, mk = style[meth]
            g = df[(df.method == meth) & (df.k == k)].sort_values("N")
            ok = g[g.finished]
            if meth == "jfnk-noprec":   # never finishes: marker at its wall cap, no projection
                cens = g[~g.finished]
                ax.loglog(cens.N, cens.wall_s, mk, color=col, ms=4, label=names[meth])
                continue
            if meth.startswith("scipy-"):   # finished: filled; DNF: hollow on the cap line
                ax.loglog(ok.N, ok.wall_s, "-", color=col, lw=0.8)
                ax.loglog(ok.N, ok.wall_s, mk, color=col, ms=3.5, label=names[meth])
                cens = g[~g.finished]
                ax.loglog(cens.N, np.full(len(cens), 90.0), mk, mfc="none", color=col, ms=4.5)
                continue
            dnf = g[~g.finished & np.isfinite(g.t_eff_s)]
            gg = g[np.isfinite(g.t_eff_s)]
            ax.loglog(gg.N, gg.t_eff_s, "-", color=col, lw=0.8)
            ax.loglog(ok.N, ok.t_eff_s, mk, color=col, ms=4, label=names[meth])
            ax.loglog(dnf.N, dnf.t_eff_s, mk, mfc="none", color=col, ms=4)
        ax.text(0.04, 0.96, f"k = {k}", transform=ax.transAxes, va="top", fontsize=8)
        ax.set_xlabel(Lb["N"])
        xt = [v for v in Ns if v in set(df[df.k == k].N)]
        ax.xaxis.set_major_locator(FixedLocator(xt))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, pos=None: (f"{v / 1000:g}k" if v >= 1000 else f"{v:g}")
                                                   .replace(".", "," if lang == "uk" else ".")
                                                   .replace("k", " тис." if lang == "uk" else "k")))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.tick_params(axis="x", labelsize=6, rotation=90)
        ax._no_comma = True
    np.atleast_1d(axs)[0].set_ylabel(Lb["wall"])
    h, l = np.atleast_1d(axs)[0].get_legend_handles_labels()
    h.append(Line2D([], [], color="0.5", ls=":", lw=0.8))
    l.append("ліміт 90 с (порожні на лінії: не завершено; вище: прогноз)" if lang == "uk"
             else "90 s cap (hollow on the line: DNF; hollow above: projection)")
    # legend below the panels (tight_layout in save_both ignores figure legends; bbox 'tight' keeps it)
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=6.3, frameon=False, bbox_to_anchor=(0.5, 0.0))


save_both(draw_wall, "e5_wall_time", figsize=(7.2, 3.3))


def draw_fill(fig, lang, Lb):
    ax1, ax2 = fig.subplots(1, 2)
    for c, k in enumerate(Ks):
        g = cfg[cfg.k == k].sort_values("N")
        ax1.loglog(g.N, g.newton_fill_LU, "o-", color=COLORS[c], ms=4, label=f"k = {k}")
        ax1.loglog(g.N, g.jfnk_fill_ILU, "s--", color=COLORS[c], ms=3, lw=0.8)
        ax2.loglog(g.N, g["newton_peak_minus_base_MB"], "o-", color=COLORS[c], ms=4, label=f"k = {k}")
        ax2.loglog(g.N, g["jfnk_peak_minus_base_MB"], "s--", color=COLORS[c], ms=3, lw=0.8)
    ax1.set_xlabel(Lb["N"]); ax1.set_ylabel(Lb["fill"])
    ax2.set_xlabel(Lb["N"])
    ax2.set_ylabel("пікова додаткова пам'ять, МБ" if lang == "uk" else "peak extra memory, MB")
    ax1.legend(fontsize=6.3, title=("суцільні: LU, штрих: ILU" if lang == "uk" else "solid: LU, dashed: ILU"),
               title_fontsize=6.3)
    ax1._no_comma = True
    ax2._no_comma = True


save_both(draw_fill, "e5_fill_memory", figsize=(6.3, 2.6))


def draw_rule(fig, lang, Lb):
    ax = fig.subplots(1, 1)
    h_pts = []
    for lab, mk, col in ((0, "o", COLORS[0]), (1, "^", COLORS[1])):
        sel = yb == lab
        h_pts.append(ax.scatter(F[sel, 0], F[sel, 2], marker=mk, color=col, s=28, zorder=3,
                                label=Lb["newton"] if lab == 0 else Lb["jfnk"]))
    if (~cert).any():
        h_pts.append(ax.scatter(F_all[~cert, 0], F_all[~cert, 2], marker="s", facecolors="none",
                                edgecolors="0.5", s=28, zorder=3,
                                label=("обидва не завершено" if lang == "uk" else "both DNF (excluded)")))
    # thresholds of the two stumps fitted on all certain configurations (drawn if the feature is on an axis)
    dec = (lambda v: f"{v:.3f}".replace(".", ",")) if lang == "uk" else (lambda v: f"{v:.3f}")
    feat_sym = {0: "lg $n$", 2: "lg $\\hat\\varphi$"}
    h_thr, vlines = [], []
    if len(set(yb)) > 1:
        specs = [(slice(0, 2), [0, 1], "k", "-.", "поріг за (lg $n$, lg nnz/$n$)" if lang == "uk"
                  else "stump on (lg $n$, lg nnz/$n$)"),
                 (slice(None), [0, 1, 2, 3], "0.35", "--", "поріг за всіма ознаками" if lang == "uk"
                  else "stump on all features")]
        for cols, cmap, colr, ls, name in specs:
            f, t, sgn = fit_stump(F[:, cols], yb, Tb)
            fi = cmap[f]
            if fi not in feat_sym:
                continue
            lab = f"{name}: {feat_sym[fi]} {'>' if sgn > 0 else '<'} {dec(t)}"
            line = ax.axvline(t, color=colr, ls=ls, lw=0.9) if fi == 0 else ax.axhline(t, color=colr, ls=ls, lw=0.9)
            if fi == 0:
                vlines.append(t)
            line.set_label(lab)
            h_thr.append(line)
    # point labels: beside each column (left of it if a vertical threshold line would cross them),
    # stacked so that the labels of one column do not overlap
    ylo, yhi = F_all[:, 2].min(), F_all[:, 2].max()
    gap = 0.045 * (yhi - ylo)
    for N_ in np.unique(cfg.N.values):
        idx = np.flatnonzero(cfg.N.values == N_)
        idx = idx[np.argsort(F_all[idx, 2])]
        ylab = F_all[idx, 2].copy()
        for a in range(1, len(ylab)):
            ylab[a] = max(ylab[a], ylab[a - 1] + gap)
        ylab -= max(0.0, (ylab[-1] - F_all[idx[-1], 2]) / 2)        # re-centre the stack
        x0 = F_all[idx[0], 0]
        left = any(x0 < v < x0 + 0.25 for v in vlines)
        for a, i in enumerate(idx):
            ax.annotate(f"k={cfg.k[i]}", xy=(F_all[i, 0], F_all[i, 2]),
                        xytext=(F_all[i, 0] + (-0.05 if left else 0.05), ylab[a]),
                        textcoords="data", fontsize=5.5, va="center", ha="right" if left else "left",
                        arrowprops=dict(arrowstyle="-", lw=0.3, color="0.6", shrinkA=0, shrinkB=2))
    ax.set_xlim(F_all[:, 0].min() - 0.3, F_all[:, 0].max() + 0.3)
    ax.set_xlabel("lg $n$")
    ax.set_ylabel("lg $\\hat\\varphi$ (оцінка заповнення RCM)" if lang == "uk"
                  else "lg $\\hat\\varphi$ (RCM fill estimate)")
    leg1 = ax.legend(handles=h_pts, fontsize=6.5, title=Lb["best"], title_fontsize=6.5, loc="upper left")
    ax.add_artist(leg1)
    if h_thr:
        ax.legend(handles=h_thr, fontsize=6, loc="lower right",
                  title=("JFNK(ILU), якщо:" if lang == "uk" else "JFNK(ILU) if:"), title_fontsize=6)


save_both(draw_rule, "e5_switching_rule", figsize=(4.6, 3.4))
print("E5b done")
