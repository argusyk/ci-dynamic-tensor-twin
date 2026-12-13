"""E3 figures (resilience curves, stage heat maps, frequency/compromise, loss overview) from the saved
E3 results.

Called at the end of e3_case_study.py; can also be run alone to redraw from results/e3_runs.csv,
results/e3_tensors.csv and results/e3_traj.npz.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common import RES
from src.plotting import FIG_DIR, L as LABELS, save_both, COLORS, CRIT, SUB, decimal_comma, check_uk_text
from src.scenarios import T0, DUR


def make_figures():
    runs = pd.read_csv(RES / "e3_runs.csv")
    tens = pd.read_csv(RES / "e3_tensors.csv")
    z = np.load(RES / "e3_traj.npz", allow_pickle=False)
    traj = {}
    for key in z.files:
        if "__" in key:
            run, field = key.split("__")
            traj.setdefault(run, {})[field] = z[key]
    th = z["t"] / 3600
    kinds = [str(k) for k in z["asset_kinds"]]
    sel = tens[(tens.scenario == "S3") & (tens.p0 == 0.7)]

    def draw_curves(fig, lang, Lb):
        axs = fig.subplots(3, 4, sharex=True, sharey=True)
        for i, cr in enumerate(CRIT):
            for j, sb in enumerate(SUB):
                ax = axs[i, j]
                for k, name in enumerate(("S1", "S2", "S3")):
                    ax.plot(th, traj[f"{name}_p0.7_ad0"]["S"][:, 4 * i + j], color=COLORS[k],
                            lw=1.1, label=Lb["scen"][name])
                ax.plot(th, traj["S3_p0.7_ad1"]["S"][:, 4 * i + j], color=COLORS[2], ls="--", lw=1.0,
                        label=Lb["scen"]["S3"] + (", адапт." if lang == "uk" else ", adaptive"))
                ax.axvspan(T0 / 3600, (T0 + DUR) / 3600, color="0.85", lw=0, zorder=0)
                if i == 0:
                    ax.set_title(Lb["sub"][sb])
                if j == 0:
                    ax.set_ylabel(Lb["crit"][cr], fontsize=7.5)
                if i == 2:
                    ax.set_xlabel(Lb["time_h"])
                ax.set_ylim(0, 1.03)
        axs[0, 0].legend(loc="lower right", fontsize=6.2)

    save_both(draw_curves, "e3_resilience_curves", figsize=(7.0, 5.2))

    def draw_heat(fig, lang, Lb):
        axs = fig.subplots(2, 3)
        im = None
        for r_, ad in enumerate((False, True)):
            s = sel[sel.adaptive == ad]
            for k, col in enumerate(("S_before", "S_during", "S_after")):
                ax = axs[r_, k]
                M = s.pivot(index="criterion", columns="subsystem", values=col).loc[CRIT, SUB].values
                im = ax.imshow(M, vmin=0.4, vmax=1.0, cmap="viridis")
                for a in range(3):
                    for b in range(4):
                        txt = f"{M[a, b]:.2f}"
                        if lang == "uk":
                            txt = txt.replace(".", ",")
                        ax.text(b, a, txt, ha="center", va="center", fontsize=6.5,
                                color="w" if M[a, b] < 0.75 else "k")
                ax.set_xticks(range(4), SUB)
                ax.set_yticks(range(3), ["F", "D", "Rc"])
                ax.grid(False)
                if r_ == 0:
                    ax.set_title(Lb["stage"][k])
                if k == 0:
                    ax.set_ylabel(Lb["adaptive_on"] if ad else Lb["adaptive_off"], fontsize=7)
        cb = fig.colorbar(im, ax=axs, shrink=0.8)
        if lang == "uk":
            decimal_comma(cb.ax, "y")

    # saved without tight_layout (colorbar spanning all axes)
    for lang in ("en", "uk"):
        fig = plt.figure(figsize=(6.3, 3.6))
        draw_heat(fig, lang, LABELS[lang])
        fig.savefig(FIG_DIR / f"e3_stage_heatmaps_{lang}.png", dpi=300, bbox_inches="tight")
        if lang == "uk":
            check_uk_text(fig, "e3_stage_heatmaps")
        plt.close(fig)

    def draw_freq(fig, lang, Lb):
        ax1, ax2 = fig.subplots(1, 2)
        for k, name in enumerate(("S1", "S2", "S3")):
            ax1.plot(th, traj[f"{name}_p0.7_ad0"]["fdev"], color=COLORS[k], label=Lb["scen"][name])
        ax1.plot(th, traj["S3_p0.7_ad1"]["fdev"], color=COLORS[2], ls="--",
                 label=Lb["scen"]["S3"] + (", адапт." if lang == "uk" else ", adaptive"))
        ax1.set_xlim(0, 2.0)
        ax1.set_xlabel(Lb["time_h"])
        ax1.set_ylabel(Lb["freq_dev"])
        ax1.legend(fontsize=6.5)
        names = {"en": {"CC": "control centre", "RTU": "RTU", "GOV": "governor", "AGG": "load aggregator",
                        "PLC": "water PLC"},
                 "uk": {"CC": "центр керування", "RTU": "віддалений термінал", "GOV": "регулятор турбіни",
                        "AGG": "агрегатор навантаження", "PLC": "ПЛК водопостачання"}}[lang]
        for k, kind in enumerate(("CC", "RTU", "GOV", "AGG", "PLC")):
            idx = [i for i, kk in enumerate(kinds) if kk == kind]
            ax2.plot(th, traj["S3_p0.7_ad0"]["C"][:, idx].mean(1), color=COLORS[k], label=names[kind])
        ax2.set_xlim(0, 3.0)
        ax2.set_xlabel(Lb["time_h"])
        ax2.set_ylabel(Lb["compromise"] + (" (середнє)" if lang == "uk" else " (mean)"))
        ax2.legend(fontsize=6.5)

    save_both(draw_freq, "e3_frequency_compromise", figsize=(6.3, 2.6))

    def draw_overview(fig, lang, Lb):
        ax = fig.subplots(1, 1)
        width = 0.13
        x = np.arange(3)
        k = 0
        for p0 in (0.5, 0.7, 0.9):
            for ad in (False, True):
                vals = [runs[(runs.scenario == s) & (runs.p0 == p0) & (runs.adaptive == ad)].L_mean.iloc[0]
                        for s in ("S1", "S2", "S3")]
                lab = f"$p^0$={p0}" + (", " + ("адапт." if lang == "uk" else "adaptive") if ad else "")
                if lang == "uk":
                    lab = lab.replace(".", ",")
                ax.bar(x + (k - 2.5) * width, vals, width, color=COLORS[[0.5, 0.7, 0.9].index(p0)],
                       hatch="///" if ad else None, edgecolor="k", lw=0.3, label=lab)
                k += 1
        ax.set_xticks(x, [Lb["scen"][s] for s in ("S1", "S2", "S3")])
        ax.set_ylabel(Lb["loss_mean"])
        ax._comma_axes = "y"
        ax.legend(fontsize=6.5, ncol=3)

    save_both(draw_overview, "e3_loss_overview", figsize=(6.3, 2.6))


if __name__ == "__main__":
    make_figures()
    print("E3 figures redrawn")
