"""Stiff dynamic tensor model of CI cyber-resilience (D1).

State vector x = [delta | omega | xi | c | alpha | s]
  delta (nb-1) : bus angles relative to the reference generator bus (reference angle eliminated
                 -> rotational null mode removed, Jacobian non-singular)          [rad]
  omega (ng)   : generator frequency deviation                                  [rad/s]
  xi    (ng)   : governor (primary control) power                                [p.u.]
  c     (na)   : compromise level of IT/OT asset a                               [0..1]
  alpha (na)   : adaptive-defence activation of asset a                          [0..1]
  s     (12)   : resilience tensor S (3 criteria x 4 subsystems), row-major
                 order (F,G),(F,T),(F,C),(F,W),(D,G),...,(Rc,W)                  [0..1]

Physical layer (structure-preserving, lossless, Bergen-Hill type):
  theta_g' = omega_g
  M_g omega_g' = P_m,g - P_d,bus(g) + xi_g - D_g omega_g - sum_k K_gk sin(theta_g - theta_k)
  T_g xi_g' = -xi_g - (omega_g + b_g(t)) / R_g,          b_g = beta_FDI_g c_a(g)   (FDIA)
  D_l theta_l' = -P_d,l(t) - sum_k K_lk sin(theta_l - theta_k),  P_d,l = P0 (1 + lam_l c_a(l)) (LAA)
Cyber layer:
  c_a' = beta_a (1-c_a)[vartheta_a(t) + sum_b A_ab c_b](1-p_a) - gamma_a p_a c_a
  p_a  = p0_a + (p_max - p0_a) alpha_a,   alpha_a' = eta (sigmoid((c_a - c_th)/eps) - alpha_a)
Resilience layer (i in {F, D}):
  s_ij' = -[Theta_i(t)(1-P_ij) + Phi_ij] s_ij - kappa_i sum_j' W_jj'(1 - s_ij') s_ij
          + rho_ij s_Rc,j (1 - s_ij)
  s_Rc,j' = -mu_j (2 - s_F,j - s_D,j) s_Rc,j + rho_Rc (1 - s_Rc,j)
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np
import scipy.sparse as sp

from .grid import GridData, S_BASE

CRITERIA = ["F", "D", "Rc"]
SUBSYS = ["G", "T", "C", "W"]
iG, iT, iC, iW = 0, 1, 2, 3


# ----------------------------------------------------------------------------- parameters
@dataclass
class PhysParams:
    H_range: tuple = (3.0, 6.0)      # s, inertia constant on machine base, drawn U[3,6]
    D_g_pu: float = 2.0              # p.u. power / p.u. speed (machine base) generator damping
    R_pu: float = 0.05               # p.u. speed / p.u. power (machine base) droop
    Tg_range: tuple = (0.5, 2.0)     # s, governor-turbine time constant, drawn U[0.5,2]
    d_load: float = 2.0              # load frequency sensitivity (% power / % frequency)
    D_min: float = 0.01              # p.u./(rad/s), floor of load-bus damping (zero-load buses)
    seed: int = 39                   # seed for H_g, T_g draws


@dataclass
class CyberParams:
    tau_m: float = 0.02              # 1/s, threat-intensity scale (beta_a = tau_m * v_a)
    vuln: dict = field(default_factory=lambda: {"CC": 0.4, "RTU": 0.6, "GOV": 0.5,
                                                 "AGG": 0.9, "PLC": 0.7})
    gamma: float = 8e-3              # 1/s, clean-up rate (multiplied by p_a); calibrated: epidemic threshold p_c ~ 0.39
    a_star: float = 0.05             # coupling CC <-> asset
    a_ring: float = 0.10             # coupling between neighbouring substation / PLC assets
    n_random_edges: int = 3          # seeded extra IT/OT links
    p_max: float = 0.98              # max protection with full adaptive defence
    c_th: float = 0.2                # adaptive-defence trigger level
    eps: float = 0.03                # sigmoid width
    eta: float = 0.0                 # 1/s, adaptive-defence rate (0 = exogenous protection)
    eta_on: float = 1.0 / 300.0      # 1/s, value used when adaptive defence is "on"
    lam_laa: float = 0.3             # relative load increase of a fully compromised aggregator
    beta_fdi: float = 3.0            # rad/s, frequency-measurement bias at full compromise
    seed: int = 7                    # seed of the random IT/OT links


@dataclass
class ResParams:
    V: tuple = (0.2, 1.0)            # vulnerability of criteria F, D to the campaign threat
    kV: float = 4e-4                 # 1/s, threat-term rate scale
    kD: float = 1.5e-3               # 1/s, data-security stress gain
    kF: float = 1.5e-3               # 1/s, frequency stress gain
    kT: float = 0.3                  # 1/s, line-stress gain
    kL: float = 0.02                 # 1/s, LAA demand-manipulation gain
    kW: float = 1.5e-3               # 1/s, water-PLC compromise gain
    omega_tol: float = 2 * np.pi * 0.2   # rad/s, frequency tolerance (0.2 Hz)
    kappa: tuple = (5e-4, 3e-4)      # 1/s, cascade strength for F, D
    rho: tuple = ((1.5e-3, 1.5e-3, 1.5e-3, 1.5e-3), (1e-3, 1e-3, 1e-3, 1e-3))  # 1/s recovery F, D
    mu: tuple = (4e-4, 4e-4, 4e-4, 4e-4)   # 1/s, degradation of recovery capability
    rho_Rc: float = 4e-4             # 1/s, restoration of recovery capability
    # W[j, j'] = dependency of subsystem j on subsystem j' (rows/cols G,T,C,W)
    W: tuple = ((0.0, 0.0, 0.0, 0.3),    # G depends on W (cooling / feed water)
                (1.0, 0.0, 0.0, 0.0),    # T depends on G
                (0.0, 1.0, 0.0, 0.0),    # C depends on T
                (0.0, 0.0, 1.0, 0.0))    # W depends on C (pumps)


@dataclass
class Assets:
    kind: list
    subsys: np.ndarray
    vuln: np.ndarray
    gen_idx: np.ndarray       # generator index for GOV, else -1
    bus: np.ndarray           # bus for AGG / PLC, else -1
    A: sp.csr_matrix          # IT/OT coupling (na x na), zero diagonal

    @property
    def na(self):
        return len(self.kind)

    def idx(self, kind):
        return np.array([i for i, k in enumerate(self.kind) if k == kind], dtype=np.int64)


@dataclass
class Scenario:
    name: str = "S0"
    t0: float = 600.0          # s, campaign start
    dur: float = 1800.0        # s, campaign duration
    ramp: float = 60.0         # s, smooth (C2 smootherstep) edge width
    tau_c: float = 0.0         # campaign intensity (0 = no attack)
    theta_bar: np.ndarray | None = None   # per-asset intrusion pressure amplitude
    p0: np.ndarray | float = 0.7          # baseline protection (scalar or per asset)
    adaptive: bool = False


def smootherstep(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * x * (x * (6.0 * x - 15.0) + 10.0)


# ----------------------------------------------------------------------------- assets
def build_assets_case39(grid: GridData, cp: CyberParams, n_agg=8, pump_buses=(3, 7, 15, 20),
                        rtu_buses=(5, 13, 16, 25)):
    """IT/OT asset set for case39: CC + 4 RTU (T), 10 GOV (G), 8 AGG (C), 4 PLC (W)."""
    is_gen = np.zeros(grid.nb, bool)
    is_gen[grid.gen_bus] = True
    load_buses = np.nonzero((~is_gen) & (grid.P_d > 0))[0]
    agg_buses = load_buses[np.argsort(-grid.P_d[load_buses])][:n_agg]
    kinds, subs, gidx, bus = ["CC"], [iT], [-1], [-1]
    for b in rtu_buses:
        kinds.append("RTU"); subs.append(iT); gidx.append(-1); bus.append(b)
    for g in range(grid.ng):
        kinds.append("GOV"); subs.append(iG); gidx.append(g); bus.append(int(grid.gen_bus[g]))
    for b in agg_buses:
        kinds.append("AGG"); subs.append(iC); gidx.append(-1); bus.append(int(b))
    for b in pump_buses:
        assert not is_gen[b]
        kinds.append("PLC"); subs.append(iW); gidx.append(-1); bus.append(int(b))
    na = len(kinds)
    A = _asset_graph(kinds, bus, cp)
    vuln = np.array([cp.vuln[k] for k in kinds])
    return Assets(kinds, np.array(subs), vuln, np.array(gidx), np.array(bus), A)


def build_assets_synthetic(grid: GridData, cp: CyberParams, frac_attacked=0.05, seed=0):
    """Synthetic grids: CC (T), 2 GOV (G), aggregators at 5 % of load buses (C), 2 PLC (W)."""
    rng = np.random.default_rng(seed + 1000)
    is_gen = np.zeros(grid.nb, bool)
    is_gen[grid.gen_bus] = True
    loads = np.nonzero(~is_gen)[0]
    n_agg = max(1, int(round(frac_attacked * len(loads))))
    sel = rng.choice(len(loads), size=n_agg + 2, replace=False)
    agg_buses = np.sort(loads[sel[:n_agg]])
    pump_buses = loads[sel[n_agg:]]
    gens = rng.choice(grid.ng, size=2, replace=False)
    kinds, subs, gidx, bus = ["CC"], [iT], [-1], [-1]
    for g in gens:
        kinds.append("GOV"); subs.append(iG); gidx.append(int(g)); bus.append(int(grid.gen_bus[g]))
    for b in agg_buses:
        kinds.append("AGG"); subs.append(iC); gidx.append(-1); bus.append(int(b))
    for b in pump_buses:
        kinds.append("PLC"); subs.append(iW); gidx.append(-1); bus.append(int(b))
    A = _asset_graph(kinds, bus, cp)
    vuln = np.array([cp.vuln[k] for k in kinds])
    return Assets(kinds, np.array(subs), vuln, np.array(gidx), np.array(bus), A)


def _asset_graph(kinds, bus, cp: CyberParams):
    """Star around the control centre (asset 0) + ring of substation assets (RTU/GOV/AGG ordered
    by bus) + ring of water PLCs + one IT/OT bridge PLC<->first AGG + seeded random links."""
    na = len(kinds)
    rows, cols, vals = [], [], []

    def add(a, b, w):
        rows.extend([a, b]); cols.extend([b, a]); vals.extend([w, w])

    for a in range(1, na):
        add(0, a, cp.a_star)
    sub = [a for a in range(na) if kinds[a] in ("RTU", "GOV", "AGG")]
    sub = sorted(sub, key=lambda a: bus[a])
    for i in range(len(sub)):
        if len(sub) > 2 or i == 0:
            add(sub[i], sub[(i + 1) % len(sub)], cp.a_ring)
    plc = [a for a in range(na) if kinds[a] == "PLC"]
    for i in range(len(plc)):
        if len(plc) > 2 or i == 0:
            add(plc[i], plc[(i + 1) % len(plc)], cp.a_ring)
    agg = [a for a in range(na) if kinds[a] == "AGG"]
    if plc and agg:
        add(plc[0], agg[0], cp.a_ring)
    rng = np.random.default_rng(cp.seed)
    for _ in range(cp.n_random_edges):
        a, b = rng.choice(np.arange(1, na), size=2, replace=False)
        add(int(a), int(b), cp.a_ring)
    A = sp.csr_matrix((vals, (rows, cols)), shape=(na, na))
    A.sum_duplicates()
    A.setdiag(0.0)
    A.eliminate_zeros()
    return A


# ----------------------------------------------------------------------------- model
class Model:
    def __init__(self, grid: GridData, assets: Assets, scen: Scenario,
                 pp: PhysParams | None = None, cp: CyberParams | None = None,
                 rp: ResParams | None = None, physical: bool = True):
        self.grid, self.assets, self.scen = grid, assets, scen
        self.pp = pp or PhysParams()
        self.cp = cp or CyberParams()
        self.rp = rp or ResParams()
        self.physical = physical
        self._setup()

    # ------------------------------------------------------------------ setup
    def _setup(self):
        g, a, pp, cp, rp = self.grid, self.assets, self.pp, self.cp, self.rp
        nb, ng, na = g.nb, g.ng, a.na
        self.nb, self.ng_, self.na = nb, ng, na
        ws = 2 * np.pi * g.f0
        self.omega_s = ws
        rng = np.random.default_rng(pp.seed)
        self.H = rng.uniform(*pp.H_range, size=ng)
        self.Tg = rng.uniform(*pp.Tg_range, size=ng)
        Sg = g.S_g / S_BASE
        self.M = 2 * self.H * Sg / ws                     # p.u. s^2/rad
        self.Dg = pp.D_g_pu * Sg / ws                     # p.u./(rad/s)
        self.Rg = pp.R_pu * ws / Sg                       # (rad/s)/p.u.
        is_gen = np.zeros(nb, bool)
        is_gen[g.gen_bus] = True
        self.is_gen = is_gen
        self.load_bus = np.nonzero(~is_gen)[0]            # all non-generator buses
        nl = len(self.load_bus)
        self.nl = nl
        self.Pd0_L = g.P_d[self.load_bus].copy()
        self.Dl = np.maximum(pp.d_load * self.Pd0_L / ws, pp.D_min)
        self.Pnet_g = g.P_m - g.P_d[g.gen_bus]
        # reference: generator with the largest rating
        self.r_g = int(np.argmax(g.S_g))
        self.r_b = int(g.gen_bus[self.r_g])
        nonref = np.ones(nb, bool)
        nonref[self.r_b] = False
        self.nonref = np.nonzero(nonref)[0]
        pos = -np.ones(nb, dtype=np.int64)
        pos[self.nonref] = np.arange(nb - 1)
        self.pos = pos                                    # bus -> delta index (-1 for ref)
        lpos = -np.ones(nb, dtype=np.int64)
        lpos[self.load_bus] = np.arange(nl)
        self.lpos = lpos
        gpos = -np.ones(nb, dtype=np.int64)
        gpos[g.gen_bus] = np.arange(ng)
        self.gpos = gpos
        self.ei, self.ej, self.K = g.ei, g.ej, g.K
        self.ne = len(self.ei)
        self.cap = g.cap
        # cyber
        self.beta = cp.tau_m * a.vuln
        self.gam = np.full(na, cp.gamma)
        self.A = a.A.tocsr()
        sc = self.scen
        self.theta_bar = np.zeros(na) if sc.theta_bar is None else np.asarray(sc.theta_bar, float)
        self.p0 = np.broadcast_to(np.asarray(sc.p0, float), (na,)).copy()
        self.pmax = cp.p_max
        self.eta = cp.eta_on if sc.adaptive else cp.eta
        # LAA / FDIA / PLC couplings
        agg = a.idx("AGG")
        self.laa_a = agg
        self.laa_l = lpos[a.bus[agg]] if len(agg) else np.zeros(0, np.int64)
        assert np.all(self.laa_l >= 0)
        self.laa_lam = np.full(len(agg), cp.lam_laa)
        gov = a.idx("GOV")
        self.fdi_a = gov
        self.fdi_g = a.gen_idx[gov]
        self.fdi_beta = np.full(len(gov), cp.beta_fdi)
        self.plc = a.idx("PLC")
        self.pump_l = lpos[a.bus[self.plc]] if len(self.plc) else np.zeros(0, np.int64)
        # subsystem averaging matrix (4 x na)
        Sel = np.zeros((4, na))
        for j in range(4):
            m = a.subsys == j
            if m.sum() == 0:
                raise ValueError(f"subsystem {SUBSYS[j]} has no assets")
            Sel[j, m] = 1.0 / m.sum()
        self.Sel = Sel
        # resilience
        self.Vc = np.array(rp.V)
        self.kappa = np.array(rp.kappa)
        self.rho = np.array(rp.rho)
        self.mu = np.array(rp.mu)
        self.W = np.array(rp.W)
        # dimensions / offsets
        if self.physical:
            self.nd, self.ngs = nb - 1, ng
        else:
            self.nd, self.ngs = 0, 0
        self.od = 0
        self.ow = self.nd
        self.oxi = self.ow + self.ngs
        self.oc = self.oxi + self.ngs
        self.oal = self.oc + na
        self.os = self.oal + na
        self.n = self.os + 12
        self.F0 = np.zeros(self.ne)   # pre-attack flows, set by equilibrium()
        self.nfev = 0
        self.njev = 0

    # ------------------------------------------------------------------ helpers
    def pulse(self, t):
        sc = self.scen
        return smootherstep((t - sc.t0) / sc.ramp) - smootherstep((t - sc.t0 - sc.dur) / sc.ramp)

    def theta_full(self, d):
        th = np.zeros(self.nb)
        th[self.nonref] = d
        return th

    def split(self, x):
        return (x[self.od:self.ow], x[self.ow:self.oxi], x[self.oxi:self.oc],
                x[self.oc:self.oal], x[self.oal:self.os], x[self.os:])

    # ------------------------------------------------------------------ physics
    def _phys(self, d, w, xi, c):
        th = self.theta_full(d)
        dth = th[self.ei] - th[self.ej]
        F = self.K * np.sin(dth)
        Pflow = np.bincount(self.ei, F, self.nb) - np.bincount(self.ej, F, self.nb)
        Pd = self.Pd0_L.copy()
        if len(self.laa_a):
            Pd[self.laa_l] *= 1.0 + self.laa_lam * c[self.laa_a]
        thdot_L = (-Pd - Pflow[self.load_bus]) / self.Dl
        return th, dth, F, Pflow, thdot_L

    # ------------------------------------------------------------------ RHS
    def f(self, t, x):
        self.nfev += 1
        d, w, xi, c, al, s = self.split(x)
        out = np.empty_like(x)
        pi = self.pulse(t)
        if self.physical:
            th, dth, F, Pflow, thdot_L = self._phys(d, w, xi, c)
            thdot = np.empty(self.nb)
            thdot[self.grid.gen_bus] = w
            thdot[self.load_bus] = thdot_L
            out[self.od:self.ow] = thdot[self.nonref] - w[self.r_g]
            out[self.ow:self.oxi] = (self.Pnet_g + xi - self.Dg * w - Pflow[self.grid.gen_bus]) / self.M
            bias = np.zeros(self.ng_)
            if len(self.fdi_a):
                bias[self.fdi_g] = self.fdi_beta * c[self.fdi_a]
            out[self.oxi:self.oc] = (-xi - (w + bias) / self.Rg) / self.Tg
        # cyber
        p = self.p0 + (self.pmax - self.p0) * al
        u = self.theta_bar * pi + self.A @ c
        out[self.oc:self.oal] = self.beta * (1 - c) * u * (1 - p) - self.gam * p * c
        if self.eta > 0:
            z = (c - self.cp.c_th) / self.cp.eps
            out[self.oal:self.os] = self.eta * (_sigmoid(z) - al)
        else:
            out[self.oal:self.os] = 0.0
        # resilience
        Phi = self._stress(x, c, w if self.physical else None,
                           (dth, F, thdot_L) if self.physical else None)
        Pj = self.Sel @ p
        Th = self.rp.kV * self.Vc * self.scen.tau_c * pi          # (2,)
        SFD = s[:8].reshape(2, 4)
        sR = s[8:]
        R = Th[:, None] * (1 - Pj[None, :]) + Phi + self.kappa[:, None] * ((1 - SFD) @ self.W.T)
        out[self.os:self.os + 8] = (-R * SFD + self.rho * sR[None, :] * (1 - SFD)).ravel()
        out[self.os + 8:] = -self.mu * (2 - s[0:4] - s[4:8]) * sR + self.rp.rho_Rc * (1 - sR)
        return out

    def _stress(self, x, c, w, phys):
        rp = self.rp
        Phi = np.zeros((2, 4))
        Phi[1, :] = rp.kD * (self.Sel @ c)
        wt2 = rp.omega_tol ** 2
        laa_term = rp.kL * np.mean((self.laa_lam * c[self.laa_a]) ** 2) if len(self.laa_a) else 0.0
        plc_term = rp.kW * np.mean(c[self.plc]) if len(self.plc) else 0.0
        if phys is not None:
            dth, F, thdot_L = phys
            Phi[0, iG] = rp.kF * np.mean(w ** 2) / wt2
            Phi[0, iT] = rp.kT * np.mean(((F - self.F0) / self.cap) ** 2)
            Phi[0, iC] = rp.kF * np.mean(thdot_L ** 2) / wt2 + laa_term
            Phi[0, iW] = plc_term + (rp.kF * np.mean(thdot_L[self.pump_l] ** 2) / wt2
                                     if len(self.pump_l) else 0.0)
        else:
            Phi[0, iC] = laa_term
            Phi[0, iW] = plc_term
        return Phi

    # ------------------------------------------------------------------ Jacobian
    def jac(self, t, x):
        """Analytic sparse Jacobian df/dx (CSR)."""
        self.njev += 1
        d, w, xi, c, al, s = self.split(x)
        rp, cp = self.rp, self.cp
        rows, cols, vals = [], [], []

        def add(r, cc, v):
            rows.append(np.asarray(r, dtype=np.int64).ravel())
            cols.append(np.asarray(cc, dtype=np.int64).ravel())
            vals.append(np.asarray(v, dtype=float).ravel())

        pi = self.pulse(t)
        p = self.p0 + (self.pmax - self.p0) * al
        Pj = self.Sel @ p
        SFD = s[:8].reshape(2, 4)
        sR = s[8:]
        os_ = self.os
        # rows of resilience F/D: index os + 4*i + j
        rowFD = os_ + np.arange(8).reshape(2, 4)
        wt2 = rp.omega_tol ** 2

        if self.physical:
            th, dth, F, Pflow, thdot_L = self._phys(d, w, xi, c)
            kc = self.K * np.cos(dth)
            ei, ej = self.ei, self.ej
            # Laplacian Lc entries (r, q, v): d Pflow_r / d theta_q
            lr = np.r_[ei, ej, ei, ej]
            lq = np.r_[ej, ei, ei, ej]
            lv = np.r_[-kc, -kc, kc, kc]
            qpos = self.pos[lq]
            okq = qpos >= 0
            # load-bus angle rows: delta_l' = thdot_l - w_r ; d thdot_l/d theta = -Lc[l,:]/D_l
            isL = ~self.is_gen[lr]
            m = isL & okq
            rpos = self.pos[lr[m]]
            okr = rpos >= 0
            add(self.od + rpos[okr], self.od + qpos[m][okr],
                -lv[m][okr] / self.Dl[self.lpos[lr[m]][okr]])
            # gen-bus angle rows: delta_g' = w_g - w_r
            gb = self.grid.gen_bus
            gnr = np.nonzero(gb != self.r_b)[0]
            add(self.od + self.pos[gb[gnr]], self.ow + gnr, np.ones(len(gnr)))
            add(self.od + np.arange(self.nd), np.full(self.nd, self.ow + self.r_g), -np.ones(self.nd))
            # LAA in load angle rows
            if len(self.laa_a):
                lb = self.load_bus[self.laa_l]
                add(self.od + self.pos[lb], self.oc + self.laa_a,
                    -self.Pd0_L[self.laa_l] * self.laa_lam / self.Dl[self.laa_l])
            # omega rows
            m = self.is_gen[lr] & okq
            gi = self.gpos[lr[m]]
            add(self.ow + gi, self.od + qpos[m], -lv[m] / self.M[gi])
            ar = np.arange(self.ng_)
            add(self.ow + ar, self.ow + ar, -self.Dg / self.M)
            add(self.ow + ar, self.oxi + ar, 1.0 / self.M)
            # xi rows
            add(self.oxi + ar, self.ow + ar, -1.0 / (self.Rg * self.Tg))
            add(self.oxi + ar, self.oxi + ar, -1.0 / self.Tg)
            if len(self.fdi_a):
                gg = self.fdi_g
                add(self.oxi + gg, self.oc + self.fdi_a, -self.fdi_beta / (self.Rg[gg] * self.Tg[gg]))
            # ---- physical stress rows (d R_Fj / d x), multiplied by -s_Fj
            # Phi_FG
            add(np.full(self.ng_, rowFD[0, iG]), self.ow + ar,
                -SFD[0, iG] * rp.kF * 2 * w / (self.ng_ * wt2))
            # Phi_FT: (2kT/ne) sum_e (dF_e/cap_e^2) kc_e (e_i - e_j)
            ge = (2 * rp.kT / self.ne) * (F - self.F0) / self.cap ** 2 * kc
            gT = np.bincount(ei, ge, self.nb) - np.bincount(ej, ge, self.nb)
            add(np.full(self.nd, rowFD[0, iT]), self.od + np.arange(self.nd),
                -SFD[0, iT] * gT[self.nonref])
            # Phi_FC freq part: (2kF/(nl wt2)) sum_l thdot_l * d thdot_l/dx
            for (jj, lset, nset) in ((iC, None, self.nl), (iW, self.pump_l, len(self.pump_l))):
                if nset == 0:
                    continue
                wl = np.zeros(self.nl)
                if lset is None:
                    wl[:] = thdot_L
                else:
                    np.add.at(wl, lset, thdot_L[lset])
                wl *= 2 * rp.kF / (nset * wt2)
                coef = wl / self.Dl                              # per load (position)
                # gradient wrt theta: -sum_l coef_l Lc[l,:]
                mL = isL = ~self.is_gen[lr]
                gth = np.zeros(self.nb)
                np.add.at(gth, lq[mL], -coef[self.lpos[lr[mL]]] * lv[mL])
                add(np.full(self.nd, rowFD[0, jj]), self.od + np.arange(self.nd),
                    -SFD[0, jj] * gth[self.nonref])
                if len(self.laa_a):
                    add(np.full(len(self.laa_a), rowFD[0, jj]), self.oc + self.laa_a,
                        -SFD[0, jj] * coef[self.laa_l] * (-self.Pd0_L[self.laa_l] * self.laa_lam))
            Phi = self._stress(x, c, w, (dth, F, thdot_L))
        else:
            Phi = self._stress(x, c, None, None)

        # ---- cyber rows
        na = self.na
        aa = np.arange(na)
        u = self.theta_bar * pi + self.A @ c
        oneminp = 1 - p
        add(self.oc + aa, self.oc + aa, -self.beta * u * oneminp - self.gam * p)
        Acoo = self.A.tocoo()
        add(self.oc + Acoo.row, self.oc + Acoo.col,
            (self.beta * (1 - c) * oneminp)[Acoo.row] * Acoo.data)
        dp_dal = self.pmax - self.p0
        add(self.oc + aa, self.oal + aa, (-self.beta * (1 - c) * u - self.gam * c) * dp_dal)
        if self.eta > 0:
            z = (c - cp.c_th) / cp.eps
            sg = _sigmoid(z)
            add(self.oal + aa, self.oc + aa, self.eta * sg * (1 - sg) / cp.eps)
            add(self.oal + aa, self.oal + aa, np.full(na, -self.eta))
        # ---- resilience rows: cyber-dependent stresses
        Th = rp.kV * self.Vc * self.scen.tau_c * pi
        # d R_ij / d alpha_a = -Th_i * dP_j/dalpha_a = -Th_i * Sel[j,a]*dp_dal[a]
        for i in range(2):
            for j in range(4):
                m = self.Sel[j] > 0
                idx = np.nonzero(m)[0]
                add(np.full(len(idx), rowFD[i, j]), self.oal + idx,
                    SFD[i, j] * Th[i] * self.Sel[j, idx] * dp_dal[idx])
        # Phi_Dj = kD Sel c
        for j in range(4):
            idx = np.nonzero(self.Sel[j] > 0)[0]
            add(np.full(len(idx), rowFD[1, j]), self.oc + idx, -SFD[1, j] * rp.kD * self.Sel[j, idx])
        # LAA term in Phi_FC
        if len(self.laa_a):
            add(np.full(len(self.laa_a), rowFD[0, iC]), self.oc + self.laa_a,
                -SFD[0, iC] * rp.kL * 2 * self.laa_lam ** 2 * c[self.laa_a] / len(self.laa_a))
        if len(self.plc):
            add(np.full(len(self.plc), rowFD[0, iW]), self.oc + self.plc,
                np.full(len(self.plc), -SFD[0, iW] * rp.kW / len(self.plc)))
        # ---- resilience block (12 x 12)
        R = Th[:, None] * (1 - Pj[None, :]) + Phi + self.kappa[:, None] * ((1 - SFD) @ self.W.T)
        for i in range(2):
            for j in range(4):
                r = rowFD[i, j]
                add([r], [r], [-R[i, j] - self.rho[i, j] * sR[j]])
                for jp in range(4):
                    if self.W[j, jp] != 0:
                        add([r], [rowFD[i, jp]], [self.kappa[i] * self.W[j, jp] * SFD[i, j]])
                add([r], [os_ + 8 + j], [self.rho[i, j] * (1 - SFD[i, j])])
        for j in range(4):
            r = os_ + 8 + j
            add([r], [r], [-self.mu[j] * (2 - s[j] - s[4 + j]) - rp.rho_Rc])
            add([r], [os_ + j], [self.mu[j] * sR[j]])
            add([r], [os_ + 4 + j], [self.mu[j] * sR[j]])

        rows = np.concatenate(rows)
        cols = np.concatenate(cols)
        vals = np.concatenate(vals)
        J = sp.csr_matrix((vals, (rows, cols)), shape=(self.n, self.n))
        J.sum_duplicates()
        return J

    def jac_fd(self, t, x, rel=1e-6):
        """Central finite-difference Jacobian (dense) for validation."""
        n = self.n
        J = np.zeros((n, n))
        for k in range(n):
            hk = rel * max(1.0, abs(x[k]))
            xp = x.copy(); xp[k] += hk
            xm = x.copy(); xm[k] -= hk
            J[:, k] = (self.f(t, xp) - self.f(t, xm)) / (2 * hk)
        return J

    # ------------------------------------------------------------------ equilibrium
    def initial_state(self):
        x = np.zeros(self.n)
        if self.physical:
            x[self.od:self.ow] = (self.grid.theta0 - self.grid.theta0[self.r_b])[self.nonref]
        if self.eta > 0:
            x[self.oal:self.os] = _sigmoid((0.0 - self.cp.c_th) / self.cp.eps)
        x[self.os:] = 1.0
        return x

    def equilibrium(self, tol=1e-12, maxit=50, x_start=None):
        """Unattacked equilibrium of THIS model (c = 0, s = 1) by Newton on the physical states.

        Stops at max|f| < tol, or when |f| < 1e-9 has stagnated (round-off floor on large grids).
        x_start: optional cached equilibrium (verified, then refined by the same iteration)."""
        import scipy.sparse.linalg as spla
        x = self.initial_state() if x_start is None else np.array(x_start, dtype=float)
        if not self.physical:
            return x
        t = -1e9  # far before any campaign
        idx = np.arange(self.od, self.oc)
        prev = np.inf
        for it in range(maxit):
            fx = self.f(t, x)[idx]
            fn = np.max(np.abs(fx))
            if fn < tol or (fn < 1e-9 and (fn > 0.5 * prev or x_start is not None)):
                break
            prev = fn
            J = self.jac(t, x)[idx][:, idx].tocsc()
            x[idx] -= spla.splu(J, permc_spec="MMD_AT_PLUS_A").solve(fx)
        else:
            raise RuntimeError("equilibrium Newton did not converge")
        self.set_equilibrium(x, it)
        return x

    def set_equilibrium(self, x, newton_its=None):
        t = -1e9
        d = x[self.od:self.ow]
        th = self.theta_full(d)
        self.F0 = self.K * np.sin(th[self.ei] - th[self.ej])
        self.x_eq = x.copy()
        self.eq_info = {"newton_its": newton_its, "max_abs_f": float(np.max(np.abs(self.f(t, x)))),
                        "max_angle_diff_rad": float(np.max(np.abs(th[self.ei] - th[self.ej]))),
                        "max_loading": float(np.max(np.abs(self.F0) / self.cap))}

    # ------------------------------------------------------------------ readouts
    def outputs(self, t, x):
        d, w, xi, c, al, s = self.split(x)
        res = {"s": s.copy(), "c": c.copy()}
        if self.physical:
            th, dth, F, Pflow, thdot_L = self._phys(d, w, xi, c)
            fx = self.f(t, x)
            wdot = fx[self.ow:self.oxi]
            Mtot = self.M.sum()
            res["w_coi"] = float(self.M @ w / Mtot)
            res["wdot_coi"] = float(self.M @ wdot / Mtot)
            res["w"] = w.copy()
            res["max_abs_w"] = float(np.max(np.abs(w)))
            res["max_abs_thdotL"] = float(np.max(np.abs(thdot_L)))
            res["loading_max"] = float(np.max(np.abs(F) / self.cap))
            res["max_angle_diff"] = float(np.max(np.abs(dth)))
        res["Phi"] = self._stress(x, c, w if self.physical else None,
                                  (dth, F, thdot_L) if self.physical else None)
        return res

    def describe(self):
        return {"n_states": self.n, "nb": self.nb, "ng": self.ng_, "na": self.na, "ne": self.ne,
                "physical": self.physical, "ref_gen": self.r_g, "ref_bus": self.r_b}


def _sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


# ----------------------------------------------------------------------------- readouts on trajectories
def resilience_readouts(t, S, t0, dur, thr=0.95):
    """t (m,), S (m, 12) on a uniform-ish grid -> L (3x4), stage means (3x4x3), t_rec (3x4).

    L_ij = (1/T) int (1 - s_ij) dt (trapezoid); stages: before [0,t0), during [t0,t0+dur), after.
    t_rec: time from t0 until s_ij stays >= thr for the rest of the horizon (0 if never below,
    nan if not recovered by the end of the horizon).
    """
    T = t[-1] - t[0]
    L = np.trapezoid(1 - S, t, axis=0) / T
    stages = []
    for a, b in ((t[0], t0), (t0, t0 + dur), (t0 + dur, t[-1] + 1e-9)):
        m = (t >= a) & (t < b)
        if m.sum() < 2:
            stages.append(np.mean(S[m], axis=0) if m.any() else np.full(12, np.nan))
        else:
            stages.append(np.trapezoid(S[m], t[m], axis=0) / (t[m][-1] - t[m][0]))
    trec = np.zeros(12)
    for k in range(12):
        below = np.nonzero(S[:, k] < thr)[0]
        if len(below) == 0:
            trec[k] = 0.0
        elif below[-1] == len(t) - 1:
            trec[k] = np.nan
        else:
            trec[k] = t[below[-1] + 1] - t0
    return L.reshape(3, 4), np.stack(stages, axis=-1).reshape(3, 4, 3), trec.reshape(3, 4)
