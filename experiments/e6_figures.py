"""E6 figures (speed-up, risk tensors, asset criticality) from the saved E6 results.

Called at the end of e6_ensembles.py; can also be run alone to redraw from results/e6_timing.csv,
results/e6_ensembles.json and results/e6_asset_criticality.csv.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from src.common import RES
from src.plotting import save_both, COLORS, CRIT, SUB

KINDS = ["CC", "RTU", "GOV", "AGG", "PLC"]   # asset kinds in model order (legend / colour order)


def make_figures():
    tdf = pd.read_csv(RES / "e6_timing.csv")
    js = json.loads((RES / "e6_ensembles.json").read_text(encoding="utf-8"))
    EL, CVaR = np.array(js["E_L"]), np.array(js["CVaR_0.95"])
    crit = pd.read_csv(RES / "e6_asset_criticality.csv")

    def draw_speed(fig, lang, Lb):
        ax1, ax2 = fig.subplots(1, 2)
        ax1.plot(tdf.w, tdf.speedup, "o-", color=COLORS[0], label=Lb["speedup"])
        ax1.plot(tdf.w, tdf.w, "k--", lw=0.8, label=Lb["ideal"])
        ax1.set_xlabel(Lb["workers"]); ax1.set_ylabel(Lb["speedup"]); ax1.legend()
        ax2.plot(tdf.w, tdf.efficiency, "s-", color=COLORS[1])
        ax2.set_ylim(0, 1.1)
        ax2.set_xlabel(Lb["workers"]); ax2.set_ylabel(Lb["eff"])

    save_both(draw_speed, "e6_speedup", figsize=(6.3, 2.5))

    def draw_risk(fig, lang, Lb):
        axs = fig.subplots(1, 2)
        for ax, M, title in ((axs[0], EL, Lb["EL"]), (axs[1], CVaR, Lb["cvar"])):
            ax.imshow(M, cmap="magma_r", vmin=0, vmax=max(CVaR.max(), 1e-9))
            for i in range(3):
                for j in range(4):
                    txt = f"{M[i, j]:.3f}"
                    if lang == "uk":
                        txt = txt.replace(".", ",")
                    ax.text(j, i, txt, ha="center", va="center", fontsize=6.5,
                            color="w" if M[i, j] > 0.5 * CVaR.max() else "k")
            ax.set_xticks(range(4), [Lb["sub"][j] for j in SUB], rotation=30, ha="right")
            ax.set_yticks(range(3), [Lb["crit"][i] for i in CRIT] if ax is axs[0] else [])
            ax.set_title(title); ax.grid(False); ax._no_comma = True   # categorical axes

    save_both(draw_risk, "e6_risk_tensor", figsize=(6.3, 2.8))

    def draw_crit(fig, lang, Lb):
        ax = fig.subplots(1, 1)
        c = crit.iloc[::-1]
        names = c.asset if lang == "en" else c.asset_uk
        kinds = [kd for kd in KINDS if kd in set(c.kind)]
        cols = [COLORS[kinds.index(kd)] for kd in c.kind]
        ax.barh(np.arange(len(c)), c.coef, color=cols,
                xerr=[np.maximum(c.coef - c.ci_lo, 0), np.maximum(c.ci_hi - c.coef, 0)],
                error_kw={"lw": 0.6, "capsize": 1.5})
        ax.set_yticks(np.arange(len(c)), names, fontsize=6)
        ax.axvline(0, color="k", lw=0.6)
        ax.set_xlabel(Lb["coef"])
        kname = {"en": {"CC": "CC control centre", "RTU": "RTU substation", "GOV": "GOV governor",
                        "AGG": "AGG load aggregator", "PLC": "PLC water SCADA"},
                 "uk": {"CC": "ЦК центр керування", "RTU": "ВТ віддалений термінал",
                        "GOV": "РТ регулятор турбіни", "AGG": "АН агрегатор навантаження",
                        "PLC": "ПЛК водопостачання"}}[lang]
        ax.legend(handles=[Patch(color=COLORS[i], label=kname[kd]) for i, kd in enumerate(kinds)],
                  fontsize=6, loc="lower right")
        ax._comma_axes = "x"

    save_both(draw_crit, "e6_asset_criticality", figsize=(4.5, 5.0))


if __name__ == "__main__":
    make_figures()
    print("E6 figures redrawn")
