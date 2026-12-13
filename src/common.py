"""Shared helpers for the experiment scripts: paths, JSON/CSV output, environment record."""
from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "figures"
DOCS = ROOT / "docs"
RES.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return [_default(v) if isinstance(v, (np.generic, np.ndarray)) else v for v in o.tolist()] \
            if o.dtype == object else _clean(o.tolist())
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def _clean(x):
    if isinstance(x, float):
        return None if not np.isfinite(x) else x
    if isinstance(x, list):
        return [_clean(v) for v in x]
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    return x


def save_json(obj, name):
    p = RES / name
    p.write_text(json.dumps(_clean(json.loads(json.dumps(obj, default=_default))), indent=1,
                            ensure_ascii=False), encoding="utf-8")
    return p


def env_info():
    import scipy
    import matplotlib
    try:
        import pandapower
        ppv = pandapower.__version__
    except Exception:
        ppv = None
    import psutil
    info = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "pandapower": ppv,
        "platform": platform.platform(),
        "cpu": os.environ.get("D1_CPU_LABEL") or platform.processor() or "unknown",
        "logical_cpus": psutil.cpu_count(),
        "ram_GB": round(psutil.virtual_memory().total / 2 ** 30, 1),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "cpu_percent_at_start": psutil.cpu_percent(interval=0.5),
    }
    try:
        import joblib
        info["joblib"] = joblib.__version__
    except Exception:
        pass
    return info


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.dt = time.perf_counter() - self.t0
