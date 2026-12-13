"""E4 figures (work-precision diagram, Jacobian spectra) from the saved E4 results.

Called at the end of e4_solver_efficiency.py; can also be run alone to redraw from
results/e4_solver_efficiency.csv and results/e4_spectra.npz.
"""
import json
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

from src.common import RES
from src.plotting import save_both, COLORS

METHODS = ["RK45", "DOP853", "BDF", "Radau", "SDIRK4-Newton", "SDIRK4-JFNK(ILU)",
           "SDIRK4-JFNK(noprec)", "ESDIRK2-Newton", "ESDIRK2-JFNK(ILU)", "SDIRK4-FixedPoint"]
MARKS = {"RK45": "x", "DOP853": "+", "BDF": "s", "Radau": "D", "SDIRK4-Newton": "o",
         "SDIRK4-JFNK(ILU)": "^", "SDIRK4-JFNK(noprec)": "v", "ESDIRK2-Newton": "p",
         "ESDIRK2-JFNK(ILU)": "h", "SDIRK4-FixedPoint": "*"}
PALETTE = {"BDF": COLORS[2], "Radau": COLORS[3], "SDIRK4-Newton": COLORS[0], "SDIRK4-JFNK(ILU)": COLORS[5],
           "ESDIRK2-Newton": COLORS[1], "ESDIRK2-JFNK(ILU)": COLORS[4]}


UK_NAMES = {"SDIRK4-Newton": "SDIRK4-Ньютон", "ESDIRK2-Newton": "ESDIRK2-Ньютон",
            "SDIRK4-JFNK(noprec)": "SDIRK4-JFNK (без передобумовлення)",
            "SDIRK4-FixedPoint": "SDIRK4-проста ітерація"}


def _name(meth, lang):
    return UK_NAMES.get(meth, meth) if lang == "uk" else meth


def _fmt(lang):
    return FuncFormatter(lambda v, pos=None: (f"{v:g}".replace(".", ",") if lang == "uk" else f"{v:g}"))


def make_figures(df, ev0, ev1, cap):
    df = df.copy()
    df["success"] = df.success.astype(bool)

    def draw_eff(fig, lang, Lb):
        ax = fig.subplots(1, 1)
        for k, meth in enumerate(METHODS):
            g = df[(df.method == meth) & df.success]
            if len(g):
                ax.loglog(g.wall_s, g.err_S_max, marker=MARKS[meth], ls="-",
                          color=PALETTE.get(meth, COLORS[k % 8]), ms=5, label=_name(meth, lang))
        ax.set_xlabel(Lb["wall"])
        ax.set_ylabel(Lb["err_S"])
        ok = df[df.success]
        lo, hi = ok.wall_s.min(), ok.wall_s.max()
        ticks = [v for v in (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20) if lo / 1.5 <= v <= hi * 1.5]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(_fmt(lang))
        ax.xaxis.set_minor_formatter(NullFormatter())
        dnf = df[~df.success]
        if len(dnf):
            items = []
            for meth in dict.fromkeys(dnf.method):
                rts = sorted(dnf[dnf.method == meth].rtol)
                both = len(rts) == df[df.method == meth].shape[0] and len(rts) > 1
                if both:
                    items.append(_name(meth, lang) + (" (обидва rtol)" if lang == "uk" else " (both rtol)"))
                else:
                    items.append(_name(meth, lang) + " (rtol " + ", ".join(
                        (f"{r:g}".replace(".", ",") if lang == "uk" else f"{r:g}") for r in rts) + ")")
            txt = (f"не завершено за {cap:g} с: " if lang == "uk" else f"DNF within {cap:g} s: ") + "; ".join(items)
            ax.text(0.0, -0.2, "\n".join(textwrap.wrap(txt, 95)), transform=ax.transAxes, fontsize=6,
                    va="top")
        ax.legend(fontsize=6.3, loc="best")
        ax._no_comma = True

    save_both(draw_eff, "e4_work_precision", figsize=(5.0, 3.4))

    def draw_spec(fig, lang, Lb):
        ax = fig.subplots(1, 1)
        for ev, lab, c, mk in ((ev0, Lb["equilibrium"], COLORS[0], "o"), (ev1, Lb["peak"], COLORS[1], "x")):
            e = ev[np.abs(ev) > 1e-10]
            ax.scatter(-e.real, np.abs(e.imag) + 1e-6, s=8, marker=mk, color=c, label=lab, alpha=0.7)
        ax.set_xscale("log")
        ax.set_yscale("symlog", linthresh=1e-2)
        ax.set_ylim(0.0, 2.0 * max(np.abs(ev0.imag).max(), np.abs(ev1.imag).max()))
        ax.set_xlabel("$-$Re $\\lambda$, 1/s" if lang == "en" else "$-$Re $\\lambda$, 1/с")
        ax.set_ylabel("|Im $\\lambda$|, rad/s" if lang == "en" else "|Im $\\lambda$|, рад/с")
        ax.legend()
        ax._no_comma = True

    save_both(draw_spec, "e4_spectrum", figsize=(4.5, 3.0))


if __name__ == "__main__":
    df = pd.read_csv(RES / "e4_solver_efficiency.csv")
    sp = np.load(RES / "e4_spectra.npz")
    cap = json.loads((RES / "e4_solver_efficiency.json").read_text(encoding="utf-8"))["settings"]["wall_cap_s"]
    make_figures(df, sp["eq"], sp["peak"], cap)
    print("E4 figures redrawn")
