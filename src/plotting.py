"""Plot helpers: every figure is produced twice (EN / UK) from the same drawing function."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

FIG_DIR = Path(__file__).resolve().parents[1] / "figures"
FIG_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.5,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linewidth": 0.5,
    "lines.linewidth": 1.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "figure.dpi": 100,
})

# colour-blind-safe palette (Okabe-Ito)
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000", "#F0E442"]

L = {
    "en": {
        "crit": {"F": "Functionality", "D": "Data security", "Rc": "Recovery capability"},
        "sub": {"G": "Generation", "T": "Transmission", "C": "Consumption", "W": "Water supply"},
        "stage": ["before attack", "during attack", "after attack"],
        "time_h": "time, h",
        "time_s": "time, s",
        "res": "resilience $s_{ij}$",
        "loss": "resilience loss $L$",
        "loss_mean": "mean resilience loss $\\bar L$",
        "p0": "baseline protection $p^0$",
        "h": "step size $h$",
        "err": "global error at $t=1$",
        "wall": "wall time, s",
        "rt_factor": "real-time factor",
        "workers": "worker processes $w$",
        "speedup": "speed-up $S_w$",
        "eff": "efficiency $E_w$",
        "ideal": "ideal",
        "freq_dev": "COI frequency deviation, Hz",
        "compromise": "compromise $c_a$",
        "scen": {"S0": "S0 no attack", "S1": "S1 LAA", "S2": "S2 FDIA", "S3": "S3 combined"},
        "adaptive_on": "adaptive defence on",
        "adaptive_off": "adaptive defence off",
        "static_orig": "original $RS=R\\,T\\,V\\,P$",
        "static_corr": "corrected $RS=R\\,T\\,V\\,(1-P)$",
        "protection_P": "protection $P$",
        "static_risk": "static risk $RS$",
        "violation": "min$_{t,ij}$ $(s^1-s^2)$",
        "count": "number of pairs",
        "cyber_res": "cyber+resilience (theory)",
        "full": "full coupled model",
        "adaptive_case": "cyber+resilience, adaptive defence",
        "err_S": "max error in $S$ vs reference",
        "n_states": "number of states $n$",
        "N": "buses $N$",
        "k": "mean degree $k$",
        "fill": "fill ratio nnz$(L+U)$/nnz$(J)$",
        "asset": "asset",
        "coef": "effect on total loss",
        "cvar": "CVaR$_{0.95}$",
        "EL": "$E[L]$",
        "newton": "Newton (sparse LU)",
        "jfnk": "JFNK (ILU)",
        "jfnk_np": "JFNK (no prec.)",
        "dnf": "DNF",
        "pr_stiff": "Prothero–Robinson, $\\lambda=-10^4$",
        "pr_nonstiff": "Prothero–Robinson, $\\lambda=-1$",
        "nonlin": "$y'=y\\cos t$",
        "slope": "slope",
        "eig_re": "Re $\\lambda$",
        "eig_im": "Im $\\lambda$",
        "equilibrium": "equilibrium",
        "peak": "peak attack",
        "best": "fastest",
        "predicted": "rule choice",
        "loss_total": "total loss $\\sum_{ij} L_{ij}$",
        "density": "density",
    },
    "uk": {
        "crit": {"F": "Функціональність", "D": "Захищеність даних", "Rc": "Здатність до відновлення"},
        "sub": {"G": "Генерація", "T": "Передача", "C": "Споживання", "W": "Водопостачання"},
        "stage": ["до атаки", "під час атаки", "після атаки"],
        "time_h": "час, год",
        "time_s": "час, с",
        "res": "резильєнтність $s_{ij}$",
        "loss": "втрата резильєнтності $L$",
        "loss_mean": "середня втрата резильєнтності $\\bar L$",
        "p0": "базовий рівень захисту $p^0$",
        "h": "крок $h$",
        "err": "глобальна похибка при $t=1$",
        "wall": "час обчислення, с",
        "rt_factor": "коефіцієнт реального часу",
        "workers": "кількість процесів $w$",
        "speedup": "прискорення $S_w$",
        "eff": "ефективність $E_w$",
        "ideal": "ідеальне",
        "freq_dev": "відхилення частоти ЦІ, Гц",
        "compromise": "рівень компрометації $c_a$",
        "scen": {"S0": "S0 без атаки", "S1": "S1 LAA", "S2": "S2 FDIA", "S3": "S3 комбінована"},
        "adaptive_on": "адаптивний захист увімк.",
        "adaptive_off": "адаптивний захист вимк.",
        "static_orig": "вихідна $RS=R\\,T\\,V\\,P$",
        "static_corr": "скоригована $RS=R\\,T\\,V\\,(1-P)$",
        "protection_P": "захищеність $P$",
        "static_risk": "статичний ризик $RS$",
        "violation": "min$_{t,ij}$ $(s^1-s^2)$",
        "count": "кількість пар",
        "cyber_res": "кібер+резильєнтність (теорема)",
        "full": "повна зв'язана модель",
        "adaptive_case": "кібер+резильєнтність, адаптивний захист",
        "err_S": "макс. похибка $S$ відносно еталона",
        "n_states": "кількість змінних стану $n$",
        "N": "кількість вузлів $N$",
        "k": "середній степінь $k$",
        "fill": "коефіцієнт заповнення nnz$(L+U)$/nnz$(J)$",
        "asset": "актив",
        "coef": "вплив на сумарну втрату",
        "cvar": "CVaR$_{0{,}95}$",
        "EL": "$E[L]$",
        "newton": "Ньютон (розріджений LU)",
        "jfnk": "JFNK (ILU)",
        "jfnk_np": "JFNK (без передобумовлення)",
        "dnf": "не завершено",
        "pr_stiff": "Протеро–Робінсон, $\\lambda=-10^4$",
        "pr_nonstiff": "Протеро–Робінсон, $\\lambda=-1$",
        "nonlin": "$y'=y\\cos t$",
        "slope": "нахил",
        "eig_re": "Re $\\lambda$",
        "eig_im": "Im $\\lambda$",
        "equilibrium": "рівновага",
        "peak": "пік атаки",
        "best": "найшвидший",
        "predicted": "вибір правила",
        "loss_total": "сумарна втрата $\\sum_{ij} L_{ij}$",
        "density": "щільність",
    },
}

CRIT = ["F", "D", "Rc"]
SUB = ["G", "T", "C", "W"]


def decimal_comma(ax, axes="xy"):
    """Use decimal comma on linear axes (UK version)."""
    def fmt(x, pos=None):
        s = f"{x:g}"
        return s.replace(".", ",").replace("-", "−")
    for a in axes:
        axis = ax.xaxis if a == "x" else ax.yaxis
        scale = ax.get_xscale() if a == "x" else ax.get_yscale()
        if scale == "linear":
            axis.set_major_formatter(mticker.FuncFormatter(fmt))


def check_uk_text(fig, name):
    """After drawing: warn about decimal points or Latin words left in the UK version
    (tick labels, legends, annotations)."""
    import re
    from matplotlib.text import Text
    allowed = {"LAA", "FDIA", "JFNK", "ILU", "LU", "RCM", "CVaR", "scipy", "BDF", "Radau", "SDIRK", "ESDIRK",
               "RK", "DOP", "rtol", "lg", "Re", "Im", "nnz", "Rc", "RS"}
    issues = set()
    for t in fig.findobj(Text):
        txt = t.get_text()
        if not txt or not t.get_visible():
            continue
        plain = re.sub(r"\$[^$]*\$", "", txt)          # ignore mathtext
        if re.search(r"\d\.\d", plain):
            issues.add(f"decimal point: {txt!r}")
        for w in re.findall(r"[A-Za-z]{2,}", plain):
            if w not in allowed:
                issues.add(f"latin word {w!r} in {txt!r}")
    for i in sorted(issues):
        print(f"[uk-check] {name}: {i}")
    return issues


def save_both(draw, name, figsize=(6.3, 3.0)):
    """draw(fig, lang, labels) populates a new figure; saved as <name>_en.png and <name>_uk.png."""
    paths = []
    for lang in ("en", "uk"):
        fig = plt.figure(figsize=figsize)
        draw(fig, lang, L[lang])
        if lang == "uk":
            for ax in fig.axes:
                if not getattr(ax, "_no_comma", False):
                    decimal_comma(ax, getattr(ax, "_comma_axes", "xy"))
        fig.tight_layout()
        p = FIG_DIR / f"{name}_{lang}.png"
        fig.savefig(p, dpi=300, bbox_inches="tight")
        if lang == "uk":
            check_uk_text(fig, name)
        plt.close(fig)
        paths.append(p)
    return paths
