"""E2 figures (static risk, loss vs protection, Monte-Carlo violations) from the saved E2 results.

Called at the end of e2_monotonicity.py; can also be run alone to redraw from results/e2_static.csv,
results/e2_dynamic_protection.csv, results/e2_montecarlo.csv and results/e2_monotonicity.json.
"""
import json
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.common import RES
from src.plotting import save_both, COLORS

VARIANTS = ["cr0", "full0", "cr_ad", "full_ad"]


def make_figures():
    st = pd.read_csv(RES / "e2_static.csv")
    dyn = pd.read_csv(RES / "e2_dynamic_protection.csv")
    mcdf = pd.read_csv(RES / "e2_montecarlo.csv")
    js = json.loads((RES / "e2_monotonicity.json").read_text(encoding="utf-8"))
    p_c = js["dynamic"]["epidemic_threshold_p_c"]
    tol = js["settings"]["tol_violation"]
    R, V = float(st.R.iloc[0]), float(st.V.iloc[0])

    def draw_static(fig, lang, Lb):
        ax = fig.subplots(1, 1)
        P = np.linspace(0, 1, 101)
        for k, T in enumerate((0.9, 1.0)):
            ax.plot(P, R * T * V * P, "--", color=COLORS[k],
                    label=f"{Lb['static_orig']}, T={T}".replace(".", "," if lang == "uk" else "."))
            ax.plot(P, R * T * V * (1 - P), "-", color=COLORS[k],
                    label=f"{Lb['static_corr']}, T={T}".replace(".", "," if lang == "uk" else "."))
        ax.plot([0.95], [R * 0.9 * V * 0.95], "o", color=COLORS[0], ms=5)
        ax.plot([0.7], [R * 1.0 * V * 0.7], "s", color=COLORS[1], ms=5)
        ax.plot([0.95], [R * 0.9 * V * 0.05], "o", color=COLORS[0], ms=5, mfc="none")
        ax.plot([0.7], [R * 1.0 * V * 0.3], "s", color=COLORS[1], ms=5, mfc="none")
        ax.set_xlabel(Lb["protection_P"])
        ax.set_ylabel(Lb["static_risk"])
        ax.legend(fontsize=7)

    save_both(draw_static, "e2_static_risk", figsize=(4.2, 3.0))

    def draw_dyn(fig, lang, Lb):
        axs = fig.subplots(1, 2, sharey=True)
        for ax, adaptive in zip(axs, (False, True)):
            g = dyn[dyn.adaptive == adaptive].sort_values("p0")
            for k, cr in enumerate(["F", "D", "Rc"]):
                ax.plot(g.p0, g[f"L_{cr}"], "o-", ms=3, color=COLORS[k], label=Lb["crit"][cr])
            ax.plot(g.p0, g.L_mean, "k--", lw=1, label=Lb["loss_mean"])
            ax.axvline(p_c, color="0.5", lw=0.8, ls=":")
            ax.set_xlabel(Lb["p0"])
            ax.set_title(Lb["adaptive_on"] if adaptive else Lb["adaptive_off"])
        axs[0].set_ylabel(Lb["loss"])
        axs[0].legend()

    save_both(draw_dyn, "e2_loss_vs_protection", figsize=(6.3, 2.8))

    def draw_mc(fig, lang, Lb):
        axs = fig.subplots(1, 4, sharey=True)
        names = {"cr0": Lb["cyber_res"], "full0": Lb["full"], "cr_ad": Lb["adaptive_case"],
                 "full_ad": Lb["full"] + (", адапт." if lang == "uk" else ", adaptive")}
        for ax, v in zip(axs, VARIANTS):
            x = mcdf[f"{v}_min_dS"].values
            xs = np.sign(x) * np.log10(1 + np.abs(x) / 1e-9)
            ax.hist(xs, bins=40, color=COLORS[VARIANTS.index(v)], alpha=0.85)
            ax.axvline(-np.log10(1 + tol / 1e-9), color="k", lw=0.8, ls="--")
            ax.set_title(textwrap.fill(names[v], 24), fontsize=7)
            ax.set_xlabel(("знак·lg(1+|Δ|/10⁻⁹)" if lang == "uk" else "sign·lg(1+|Δ|/10⁻⁹)"), fontsize=7)
        axs[0].set_ylabel(Lb["count"])

    save_both(draw_mc, "e2_mc_violations", figsize=(7.0, 2.6))


if __name__ == "__main__":
    make_figures()
    print("E2 figures redrawn")
