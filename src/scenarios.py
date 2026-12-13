"""Attack scenarios on case39 (+ water) and helpers to build models.

S0  no attack
S1  load-altering attack (LAA): campaign against the 5 aggregators at the 5 largest pure-load buses
S2  false-data injection (FDIA) on the frequency measurement of the 3 largest governors
S3  S1 + S2 + compromise campaign against all 4 water-SCADA PLCs
Campaign: start t0 = 600 s, duration 1800 s, C2 smootherstep edges of 60 s, horizon 6 h.
"""
from __future__ import annotations

import numpy as np

from .grid import case39_grid
from .model import (Assets, CyberParams, Model, PhysParams, ResParams, Scenario,
                    build_assets_case39)

T_HORIZON = 6 * 3600.0
T0, DUR, RAMP = 600.0, 1800.0, 60.0


def targets_case39(assets: Assets, grid, name: str) -> np.ndarray:
    na = assets.na
    tb = np.zeros(na)
    agg = assets.idx("AGG")[:5]                        # assets are ordered by load size
    gov = assets.idx("GOV")
    gov3 = gov[np.argsort(-grid.S_g[assets.gen_idx[gov]], kind="stable")[:3]]
    plc = assets.idx("PLC")
    if name in ("S1", "S3"):
        tb[agg] = 1.0
    if name in ("S2", "S3"):
        tb[gov3] = 1.0
    if name == "S3":
        tb[plc] = 1.0
    return tb


def breakpoints(sc: Scenario):
    return [sc.t0, sc.t0 + sc.ramp, sc.t0 + sc.dur, sc.t0 + sc.dur + sc.ramp]


_CACHE = {}


def case39_base(cp: CyberParams | None = None):
    cp = cp or CyberParams()
    key = id(cp)
    if "grid" not in _CACHE:
        _CACHE["grid"] = case39_grid()
    g = _CACHE["grid"]
    assets = build_assets_case39(g, cp)
    return g, assets


def make_case39_model(name="S3", p0=0.7, adaptive=False, cp=None, rp=None, pp=None,
                      physical=True, theta_bar=None, tau_c=None, t0=T0, dur=DUR):
    cp = cp or CyberParams()
    g, assets = case39_base(cp)
    tb = targets_case39(assets, g, name) if theta_bar is None else theta_bar
    if tau_c is None:
        tau_c = 0.0 if name == "S0" else 1.0
    sc = Scenario(name=name, t0=t0, dur=dur, ramp=RAMP, tau_c=tau_c, theta_bar=tb, p0=p0,
                  adaptive=adaptive)
    m = Model(g, assets, sc, pp=pp, cp=cp, rp=rp, physical=physical)
    x0 = m.equilibrium()
    return m, x0

# E6 random scenarios: see experiments/e6_ensembles.py (make_scenarios)
