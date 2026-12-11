"""E1 figure (convergence orders) from the saved E1 results.

Called at the end of e1_verification.py; can also be run alone to redraw from
results/e1_convergence.csv and results/e1_verification.json.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.common import RES
from src.plotting import save_both, COLORS


def make_figures():
    conv = pd.read_csv(RES / "e1_convergence.csv")
    orders = json.loads((RES / "e1_verification.json").read_text(encoding="utf-8"))["convergence"]
    methods = list(dict.fromkeys(conv.method))

    def draw_conv(fig, lang, Lb):
        axs = fig.subplots(1, 3, sharey=False)
        for ax, pname in zip(axs, ["pr_nonstiff", "nonlin", "pr_stiff"]):
            for k, mname in enumerate(methods):
                g = conv[(conv.problem == pname) & (conv.method == mname)]
                p = orders[f"{pname}/{mname}"]["fitted_order"]
                ax.loglog(g.h, g.error, "o-", ms=3, color=COLORS[k],
                          label=f"{mname} ({Lb['slope']} {p:.2f})".replace(".", "," if lang == "uk" else "."))
            ax.set_title(Lb[pname])
            ax.set_xlabel(Lb["h"])
            lo, hi = conv[conv.problem == pname].error.min(), conv[conv.problem == pname].error.max()
            ax.set_ylim(lo / 3, hi * 10 ** (0.35 * np.log10(hi / lo)))   # headroom for the legend
            ax.legend(loc="upper left", fontsize=6.5)
            ax._no_comma = True   # log axes: labels are powers of ten
        axs[0].set_ylabel(Lb["err"])

    save_both(draw_conv, "e1_convergence", figsize=(7.0, 2.6))


if __name__ == "__main__":
    make_figures()
    print("E1 figures redrawn")
