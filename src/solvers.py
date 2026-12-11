"""Own SDIRK/ESDIRK integrators (numpy/scipy only) + scipy baselines with wall-time caps.

Stage solvers
  'newton'      simplified Newton; ONE sparse LU (splu) of (I - h*gamma*J) reused for all stages of
                a step and across steps; refactorisation when |h/h_LU - 1| > 0.2, after a fresh
                Jacobian, or after a convergence failure. J is re-evaluated only when the Newton
                contraction rate was slow (theta > 0.1) or a convergence failure occurred.
  'jfnk'        inexact Newton; GMRES on the matrix-free operator v -> v - h*gamma*J v,
                J v ~ [f(Y + eps v) - f(Y)]/eps, eps = c sqrt(eps_mach (1 + ||Y||))/||v|| (Knoll & Keyes
                2004 form, c = jv_eps_factor = 100 by default, see E4 ablation); preconditioner ILU
                (spilu, MMD_AT_PLUS_A ordering) of (I - h*gamma*J~) refreshed rarely (|log2(h/h_P)| > 1,
                mean GMRES its > 10 per solve, or after a failure). If GMRES fails although the ILU was
                built for the current (t, h), the ILU is strengthened persistently (fill_factor x2 up to
                80, drop_tol x0.1) and the step is retried. GMRES stops at
                ||res||_2 <= max(gmres_rtol ||b||, 0.1 kappa sqrt(n)) in scaled variables (absolute floor
                10x below the Newton tolerance; without it GMRES cannot reduce round-off-level residuals
                near an equilibrium below the FD noise and fails).
  'jfnk-noprec' the same without preconditioner.
  'fixedpoint'  Y <- psi + h*gamma*f(Y).
Error control: embedded pair, err = ||h sum (b_i - bhat_i) K_i||_wrms, standard controller
h_new = h * min(5, max(0.2, 0.9 err^(-1/(q+1)))), q = order of the error estimate - 1.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from fractions import Fraction as Fr

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.integrate import solve_ivp


# ============================================================================ tableaux
@dataclass
class Tableau:
    name: str
    A: list            # exact (Fraction) or float entries
    b: list
    bhat: list
    c: list
    order: int
    emb_order: int
    exact: bool = True

    def arrays(self):
        A = np.array([[float(v) for v in row] for row in self.A])
        return A, np.array([float(v) for v in self.b]), np.array([float(v) for v in self.bhat]), \
            np.array([float(v) for v in self.c])


def sdirk4_hw() -> Tableau:
    """Hairer & Wanner (1996), Solving ODEs II, Sec. IV.6, Table 6.5: 5-stage SDIRK, gamma=1/4,
    order 4, L-stable, stiffly accurate, embedded order 3."""
    A = [[Fr(1, 4), 0, 0, 0, 0],
         [Fr(1, 2), Fr(1, 4), 0, 0, 0],
         [Fr(17, 50), Fr(-1, 25), Fr(1, 4), 0, 0],
         [Fr(371, 1360), Fr(-137, 2720), Fr(15, 544), Fr(1, 4), 0],
         [Fr(25, 24), Fr(-49, 48), Fr(125, 16), Fr(-85, 12), Fr(1, 4)]]
    A = [[Fr(v) for v in row] for row in A]
    b = list(A[-1])
    bhat = [Fr(59, 48), Fr(-17, 96), Fr(225, 32), Fr(-85, 12), Fr(0)]
    c = [Fr(1, 4), Fr(3, 4), Fr(11, 20), Fr(1, 2), Fr(1)]
    return Tableau("SDIRK4", A, b, bhat, c, order=4, emb_order=3, exact=True)


def esdirk2_trbdf2() -> Tableau:
    """TR-BDF2 as an ESDIRK (Hosea & Shampine 1996): gamma = 1 - sqrt(2)/2, c = [0, 2 gamma, 1],
    w = sqrt(2)/4; order 2, L-stable, stiffly accurate; embedded order 3."""
    g = 1 - np.sqrt(2) / 2
    w = np.sqrt(2) / 4
    A = [[0.0, 0.0, 0.0], [g, g, 0.0], [w, w, g]]
    b = [w, w, g]
    bhat = [(1 - w) / 3, (3 * w + 1) / 3, g / 3]
    c = [0.0, 2 * g, 1.0]
    return Tableau("ESDIRK2", A, b, bhat, c, order=2, emb_order=3, exact=False)


def order_conditions(tab: Tableau, which="b", max_order=4):
    """Residuals of the Butcher order conditions (trees up to order 4) and of c = A 1."""
    A = tab.A
    w = tab.b if which == "b" else tab.bhat
    c = tab.c
    s = len(c)
    one = Fr(1) if tab.exact else 1.0
    zero = Fr(0) if tab.exact else 0.0

    def mv(M, v):
        return [sum((M[i][j] * v[j] for j in range(s)), zero) for i in range(s)]

    def dot(u, v):
        return sum((u[i] * v[i] for i in range(s)), zero)

    def had(u, v):
        return [u[i] * v[i] for i in range(s)]

    ones = [one] * s
    Ac = mv(A, c)
    Ac2 = mv(A, had(c, c))
    AAc = mv(A, Ac)
    conds = [
        (1, "sum b = 1", dot(w, ones), Fr(1)),
        (2, "sum b c = 1/2", dot(w, c), Fr(1, 2)),
        (3, "sum b c^2 = 1/3", dot(w, had(c, c)), Fr(1, 3)),
        (3, "sum b A c = 1/6", dot(w, Ac), Fr(1, 6)),
        (4, "sum b c^3 = 1/4", dot(w, had(had(c, c), c)), Fr(1, 4)),
        (4, "sum b c A c = 1/8", dot(w, had(c, Ac)), Fr(1, 8)),
        (4, "sum b A c^2 = 1/12", dot(w, Ac2), Fr(1, 12)),
        (4, "sum b A A c = 1/24", dot(w, AAc), Fr(1, 24)),
    ]
    out = []
    rowsum = max(abs(float(sum((A[i][j] for j in range(s)), zero) - c[i])) for i in range(s))
    out.append({"order": 0, "condition": "c_i = sum_j a_ij", "value": rowsum, "target": 0.0,
                "residual": rowsum})
    for p, name, val, target in conds:
        if p > max_order:
            continue
        res = float(val - target) if tab.exact else float(val) - float(target)
        out.append({"order": p, "condition": name, "value": float(val), "target": float(target),
                    "residual": abs(res), "exact_zero": (val == target) if tab.exact else None})
    return out


def stability_function(tab: Tableau, z, which="b"):
    A, b, bh, c = tab.arrays()
    w = b if which == "b" else bh
    s = len(c)
    I = np.eye(s)
    z = np.atleast_1d(z).astype(complex)
    out = np.empty_like(z)
    for k, zk in enumerate(z):
        out[k] = 1 + zk * w @ np.linalg.solve(I - zk * A, np.ones(s))
    return out


def stage_order(tab: Tableau, qmax=4):
    A, b, bh, c = tab.arrays()
    q = 0
    for k in range(1, qmax + 1):
        if np.max(np.abs(A @ c ** (k - 1) - c ** k / k)) < 1e-12:
            q = k
        else:
            break
    return q


# ============================================================================ integrator
class WallCap(Exception):
    pass


@dataclass
class SolveResult:
    success: bool
    message: str
    t: float
    y: np.ndarray
    stats: dict
    ts: np.ndarray | None = None
    ys: np.ndarray | None = None
    fs: np.ndarray | None = None

    def sol(self, tq):
        """Cubic Hermite dense output (uses stored f at step end points)."""
        tq = np.atleast_1d(tq)
        ts, ys, fs = self.ts, self.ys, self.fs
        k = np.clip(np.searchsorted(ts, tq, side="right") - 1, 0, len(ts) - 2)
        h = ts[k + 1] - ts[k]
        th = ((tq - ts[k]) / h)[:, None]
        h = h[:, None]
        h00 = 2 * th ** 3 - 3 * th ** 2 + 1
        h10 = th ** 3 - 2 * th ** 2 + th
        h01 = -2 * th ** 3 + 3 * th ** 2
        h11 = th ** 3 - th ** 2
        return h00 * ys[k] + h10 * h * fs[k] + h01 * ys[k + 1] + h11 * h * fs[k + 1]


class DIRK:
    def __init__(self, tab: Tableau, fun, jac=None, rtol=1e-5, atol=1e-8, solver="newton",
                 h0=1e-4, hmax=np.inf, max_wall=None, max_steps=50_000_000, store=True,
                 fixed_h=None, maxit=None, refactor_band=0.2, theta_jac=0.1,
                 gmres_rtol=1e-2, gmres_restart=30, gmres_maxiter=None, ilu_drop=1e-4,
                 ilu_fill=10.0, ilu_escalate=True, ilu_fill_max=80.0, tstops=(), facmax=5.0, facmin=0.2, safety=0.9,
                 splu_opts=None, jv_eps_factor=100.0, gmres_atol_factor=0.1, filter_err=False,
                 fsal=True):
        self.tab = tab
        self.A, self.b, self.bhat, self.c = tab.arrays()
        self.s = len(self.c)
        self.q = min(tab.order, tab.emb_order)          # error estimate ~ h^(q+1)
        self.fun_raw, self.jac = fun, jac
        self.rtol, self.atol = rtol, atol
        self.solver = solver
        self.h0, self.hmax = h0, hmax
        self.max_wall, self.max_steps = max_wall, max_steps
        self.store, self.fixed_h = store, fixed_h
        self.maxit = maxit or (20 if solver == "fixedpoint" else 10)
        self.band = refactor_band
        self.theta_jac = theta_jac
        self.gmres_rtol, self.gmres_restart = gmres_rtol, gmres_restart
        self.gmres_maxiter = gmres_maxiter or (4 if solver == "jfnk-noprec" else 3)
        self.ilu_drop, self.ilu_fill = ilu_drop, ilu_fill
        # adaptive ILU strengthening after a GMRES failure with a fresh preconditioner
        self.ilu_escalate, self.ilu_fill_max = ilu_escalate, ilu_fill_max
        self.tstops = sorted(tstops)
        self.facmax, self.facmin, self.safety = facmax, facmin, safety
        self.kappa = max(10 * np.finfo(float).eps / rtol, min(0.03, rtol ** 0.5))
        self.stiffly_accurate = np.allclose(self.A[-1], self.b)
        self.explicit_first = self.A[0, 0] == 0.0
        # fill-reducing ordering: minimum degree on A^T + A (the iteration matrices are nearly
        # structurally symmetric); COLAMD gave ~1.4-1.6x more fill and ILU breakdowns (see README)
        self.splu_opts = splu_opts or {"permc_spec": "MMD_AT_PLUS_A"}
        self.jv_eps_factor = jv_eps_factor          # multiplier on the Knoll-Keyes FD step
        self.gmres_atol_factor = gmres_atol_factor  # GMRES abs. tol = factor*kappa*sqrt(n) (scaled)
        # error-estimate filtering err <- (I - h gamma J)^-1 err (Hairer & Wanner IV.8; Shampine):
        # default ON for tableaux whose embedded method is unbounded at infinity (ESDIRK2/TR-BDF2)
        if filter_err is None:
            Rh = abs(stability_function(tab, -1e8, "bhat")[0])
            filter_err = Rh > 1e3
        self.filter_err = filter_err
        self.fsal = fsal   # False: re-evaluate f(t_{n+1}, y_{n+1}) (ablation, see E4)

    # ------------------------------------------------------------------
    def _f(self, t, y):
        self.st["nfev"] += 1
        return self.fun_raw(t, y)

    def _wrms(self, v, sc):
        return np.sqrt(np.mean((v / sc) ** 2))

    def _build_newton(self, t, y, h, gamma):
        if self.need_jac or self.J is None:
            self.J = self.jac(t, y)
            self.st["njev"] += 1
            self.jac_fresh = True
            self.need_jac = False
            self.lu = None
        if self.lu is None or abs(h / self.h_lu - 1) > self.band:
            n = len(y)
            Mtx = (sp.identity(n, format="csc") - (h * gamma) * self.J).tocsc()
            self.lu = spla.splu(Mtx, **self.splu_opts)
            self.st["nlu"] += 1
            self.h_lu = h
            nnzlu = self.lu.L.nnz + self.lu.U.nnz
            self.st["nnz_LU_max"] = max(self.st.get("nnz_LU_max", 0), nnzlu)
            self.st["nnz_J_max"] = max(self.st.get("nnz_J_max", 0), self.J.nnz)

    def _build_prec(self, t, y, h, gamma):
        if self.solver != "jfnk":
            return
        if (self.ilu is None or self.need_prec
                or abs(np.log2(h / self.h_prec)) > 1.0):
            n = len(y)
            Jt = self.jac(t, y)
            self.st["njev"] += 1
            Mtx = (sp.identity(n, format="csc") - (h * gamma) * Jt).tocsc()
            drop = self.ilu_drop
            for attempt in range(3):
                try:
                    self.ilu = spla.spilu(Mtx, drop_tol=drop, fill_factor=self.ilu_fill,
                                          permc_spec=self.splu_opts.get("permc_spec", "COLAMD"))
                    break
                except RuntimeError:          # ILU breakdown (zero pivot after dropping)
                    self.st["ilu_breakdown"] = self.st.get("ilu_breakdown", 0) + 1
                    drop *= 1e-2
            else:
                self.ilu = spla.splu(Mtx, **self.splu_opts)
                self.st["ilu_fallback_exact"] = self.st.get("ilu_fallback_exact", 0) + 1
            self.st["nilu"] += 1
            self.h_prec = h
            self.need_prec = False
            nnzlu = self.ilu.L.nnz + self.ilu.U.nnz
            self.st["nnz_ILU_max"] = max(self.st.get("nnz_ILU_max", 0), nnzlu)
            self.st["nnz_J_max"] = max(self.st.get("nnz_J_max", 0), Jt.nnz)

    # ------------------------------------------------------------------ stage solvers
    def _stage(self, ti, psi, Y, hg, sc):
        """Solve Y = psi + hg f(ti, Y). Returns (ok, Y)."""
        eta = max(self.eta_old, 1e-16) ** 0.8
        dn_old = None
        kappa = self.kappa
        n = len(Y)
        for k in range(self.maxit):
            fY = self._f(ti, Y)
            r = Y - psi - hg * fY
            if self.solver == "newton":
                dY = self.lu.solve(-r)
                self.st["nlinsolve"] += 1
            elif self.solver == "fixedpoint":
                dY = -r
            else:
                dY, ok = self._gmres(ti, Y, fY, r, hg, sc)
                if not ok:
                    return False, Y
            Y = Y + dY
            self.st["newton_its"] += 1
            dn = self._wrms(dY, sc)
            if not np.isfinite(dn):
                return False, Y
            if k >= 1:
                theta = dn / dn_old if dn_old > 0 else 0.0
                self.theta_max = max(self.theta_max, theta)
                if theta >= 0.99:
                    return False, Y
                eta = theta / (1 - theta)
                # predicted failure within remaining iterations
                if theta ** (self.maxit - 1 - k) / (1 - theta) * dn > kappa and k > 2:
                    return False, Y
            if eta * dn <= kappa or dn < 1e-13:
                self.eta_old = eta
                return True, Y
            dn_old = dn
        return False, Y

    def _gmres(self, ti, Y, fY, r, hg, sc):
        n = len(Y)
        nY = np.linalg.norm(Y)
        epsm = np.finfo(float).eps
        f = self._f

        def mv(z):
            v = sc * z
            nv = np.linalg.norm(v)
            if nv == 0.0:
                return z * 0.0
            e = self.jv_eps_factor * np.sqrt(epsm * (1 + nY)) / nv
            Jv = (f(ti, Y + e * v) - fY) / e
            return (v - hg * Jv) / sc

        op = spla.LinearOperator((n, n), matvec=mv, dtype=float)
        Mop = None
        if self.solver == "jfnk":
            ilu = self.ilu
            Mop = spla.LinearOperator((n, n), matvec=lambda z: ilu.solve(sc * z) / sc, dtype=float)
        cnt = [0]

        def cb(_):
            cnt[0] += 1

        gatol = self.gmres_atol_factor * self.kappa * np.sqrt(n)
        z, info = spla.gmres(op, -r / sc, rtol=self.gmres_rtol, atol=gatol,
                             restart=self.gmres_restart, maxiter=self.gmres_maxiter, M=Mop,
                             callback=cb, callback_type="pr_norm")
        self.st["gmres_its"] += cnt[0]
        self.st["nlinsolve"] += 1
        self.step_gmres += cnt[0]
        self.step_linsolves += 1
        if info != 0 or not np.all(np.isfinite(z)):
            self.st["gmres_fail"] += 1
            self.step_gmres_fail += 1
            return None, False
        return sc * z, True

    # ------------------------------------------------------------------ one step
    def _step(self, t, y, fy, h, sc):
        A, c, s = self.A, self.c, self.s
        K = np.empty((s, len(y)))
        Yprev = None
        for i in range(s):
            aii = A[i, i]
            if aii == 0.0:
                K[i] = fy
                continue
            psi = y + h * (A[i, :i] @ K[:i]) if i > 0 else y.copy()
            hg = h * aii
            Y0 = psi + hg * (K[i - 1] if i > 0 else fy)
            ok, Y = self._stage(t + c[i] * h, psi, Y0, hg, sc)
            if not ok:
                return False, None, None
            K[i] = (Y - psi) / hg
            Yprev = Y
        if self.stiffly_accurate:
            ynew = Yprev
        else:
            ynew = y + h * (self.b @ K)
        err = h * ((self.b - self.bhat) @ K)
        self.K_last = K[-1].copy()
        return True, ynew, err

    # ------------------------------------------------------------------ main loop
    def solve(self, t0, y0, tf):
        self.st = dict(steps=0, accepted=0, rej_err=0, rej_conv=0, nfev=0, njev=0, nlu=0, nilu=0,
                       nlinsolve=0, gmres_its=0, gmres_fail=0, newton_its=0)
        wall0 = time.perf_counter()
        gamma = self.A[-1, -1]
        t = float(t0)
        y = np.array(y0, float)
        fy = self._f(t, y)
        h = self.fixed_h or self.h0
        self.J = None; self.lu = None; self.h_lu = None
        self.need_jac = True; self.jac_fresh = False
        self.ilu = None; self.need_prec = True; self.h_prec = None
        self.eta_old = 1.0
        ts, ys, fs = ([t], [y.copy()], [fy.copy()]) if self.store else (None, None, None)
        stops = [s for s in self.tstops if t0 < s < tf] + [tf]
        last_rejected = False
        msg = "ok"
        success = True
        while t < tf - 1e-12 * max(1.0, abs(tf)):
            if self.max_wall is not None and time.perf_counter() - wall0 > self.max_wall:
                success, msg = False, "DNF: wall-time cap"
                break
            if self.st["steps"] >= self.max_steps:
                success, msg = False, "DNF: max steps"
                break
            nxt = next(s for s in stops if s > t + 1e-12)
            h = min(h, self.hmax)
            if t + h > nxt - 1e-10 * max(1.0, abs(nxt)) or (self.fixed_h is None and t + 1.01 * h > nxt):
                h = nxt - t
            if h < 1e-14 * max(1.0, abs(t)):
                success, msg = False, "step size too small"
                break
            sc = self.atol + self.rtol * np.abs(y)
            self.theta_max = 0.0
            self.step_gmres = 0
            self.step_linsolves = 0
            self.step_gmres_fail = 0
            prec_fresh = False
            if self.solver == "newton":
                self._build_newton(t, y, h, gamma)
            elif self.solver == "jfnk":
                nilu0 = self.st["nilu"]
                self._build_prec(t, y, h, gamma)
                prec_fresh = self.st["nilu"] > nilu0
            self.st["steps"] += 1
            ok, ynew, errv = self._step(t, y, fy, h, sc)
            if not ok:
                self.st["rej_conv"] += 1
                if self.solver == "newton" and not self.jac_fresh:
                    self.need_jac = True
                    continue
                if self.solver == "jfnk":
                    self.need_prec = True
                    if prec_fresh and self.step_gmres_fail > 0 and self.ilu_escalate:
                        # GMRES failed although the ILU was just built for this (t, h):
                        # the incomplete factorisation is too weak -> keep more fill (persistent)
                        if self.ilu_fill < self.ilu_fill_max:
                            self.ilu_fill = min(2 * self.ilu_fill, self.ilu_fill_max)
                            self.ilu_drop = max(0.1 * self.ilu_drop, 1e-8)
                            self.st["ilu_escalations"] = self.st.get("ilu_escalations", 0) + 1
                            self.st["ilu_fill_final"] = self.ilu_fill
                            self.st["ilu_drop_final"] = self.ilu_drop
                            continue          # retry the same h with the stronger ILU
                h *= 0.5
                self.lu = None
                last_rejected = True
                continue
            if self.fixed_h is not None:
                err = 0.0
            else:
                if self.filter_err:
                    if self.solver == "newton":
                        errv = self.lu.solve(errv)
                        self.st["nlinsolve"] += 1
                    elif self.solver == "jfnk":
                        errv = self.ilu.solve(errv)
                sc2 = self.atol + self.rtol * np.maximum(np.abs(y), np.abs(ynew))
                err = self._wrms(errv, sc2)
            if err <= 1.0:
                t = t + h
                y = ynew
                # FSAL: for stiffly accurate tableaux use the solved last-stage derivative
                # K_s = (Y_s - psi_s)/(h gamma) (~ f(t, y) without amplifying the Newton residual
                # of stiff components); otherwise evaluate f.
                fy = self.K_last if (self.stiffly_accurate and self.fsal) else self._f(t, y)
                self.st["accepted"] += 1
                if self.store:
                    ts.append(t); ys.append(y.copy()); fs.append(fy.copy())
                self.jac_fresh = False
                if self.solver == "newton" and self.theta_max > self.theta_jac:
                    self.need_jac = True
                if self.solver == "jfnk" and self.step_linsolves > 0 and \
                        self.step_gmres / self.step_linsolves > 10:
                    self.need_prec = True
                if self.fixed_h is None:
                    fac = self.safety * (err if err > 1e-10 else 1e-10) ** (-1.0 / (self.q + 1))
                    fac = min(self.facmax if not last_rejected else 1.0, max(self.facmin, fac))
                    h = h * fac
                else:
                    h = self.fixed_h
                last_rejected = False
            else:
                self.st["rej_err"] += 1
                fac = max(self.facmin, self.safety * err ** (-1.0 / (self.q + 1)))
                h = h * fac
                last_rejected = True
        self.st["wall"] = time.perf_counter() - wall0
        self.st["t_reached"] = t
        res = SolveResult(success, msg, t, y, dict(self.st))
        if self.store:
            res.ts, res.ys, res.fs = np.array(ts), np.array(ys), np.array(fs)
        return res


# ============================================================================ scipy baselines
def run_scipy(method, fun, jac, t0, y0, tf, rtol, atol, max_wall=None, t_eval=None,
              tstops=(), first_step=None):
    """solve_ivp with a wall-time cap; integrates piecewise between breakpoints ``tstops``."""
    st = {"nfev": 0, "njev": 0, "t_reached": t0}
    wall0 = time.perf_counter()

    def f(t, y):
        st["nfev"] += 1
        if t > st["t_reached"]:
            st["t_reached"] = t
        if max_wall is not None and (st["nfev"] & 63) == 0 and time.perf_counter() - wall0 > max_wall:
            raise WallCap()
        return fun(t, y)

    kw = {}
    if method in ("BDF", "Radau", "LSODA") and jac is not None:
        def jj(t, y):
            st["njev"] += 1
            return jac(t, y).tocsc()
        kw["jac"] = jj
    edges = [t0] + [s for s in sorted(tstops) if t0 < s < tf] + [tf]
    y = np.array(y0, float)
    nlu = 0
    Ts, Ys = [], []
    msg, success = "ok", True
    try:
        for a, b in zip(edges[:-1], edges[1:]):
            te = None
            if t_eval is not None:
                te = t_eval[(t_eval >= a) & (t_eval <= b)]
                if len(Ts) and len(te) and te[0] == Ts[-1][-1]:
                    te = te[1:]
            sol = solve_ivp(f, (a, b), y, method=method, rtol=rtol, atol=atol, t_eval=te,
                            first_step=first_step, **kw)
            if not sol.success:
                success, msg = False, sol.message
                break
            nlu += getattr(sol, "nlu", 0)
            y = sol.y[:, -1].copy()
            if te is not None and len(te):
                Ts.append(sol.t); Ys.append(sol.y.T)
            st["t_reached"] = b
    except WallCap:
        success, msg = False, "DNF: wall-time cap"
    st["wall"] = time.perf_counter() - wall0
    st["nlu"] = nlu
    out = SolveResult(success, msg, st["t_reached"], y, st)
    if Ts:
        out.ts = np.concatenate(Ts)
        out.ys = np.concatenate(Ys)
    return out


def run_scipy_steps(method, fun, jac, t0, y0, tf, rtol, atol, max_wall=None, tstops=()):
    """scipy BDF/Radau driven step by step through the OdeSolver API (used in E5).

    ``jac(t, y)`` may return a sparse matrix; scipy then uses its own sparse LU (splu, default
    options). The solver is restarted at the breakpoints ``tstops`` (as for the DIRK runs).
    Counts accepted steps exactly and stops at the wall-time cap (checked inside f and after
    every step), recording the simulated time reached."""
    from scipy.integrate import BDF, DOP853, RK45, Radau
    cls = {"BDF": BDF, "Radau": Radau, "RK45": RK45, "DOP853": DOP853}[method]
    st = {"nfev": 0, "njev": 0, "nlu": 0, "steps": 0, "accepted": 0, "t_reached": t0}
    wall0 = time.perf_counter()

    def f(t, y):
        st["nfev"] += 1
        if max_wall is not None and (st["nfev"] & 15) == 0 and time.perf_counter() - wall0 > max_wall:
            raise WallCap()
        return fun(t, y)

    kw = {}
    if jac is not None and method in ("BDF", "Radau"):
        def jj(t, y):
            st["njev"] += 1
            return sp.csc_matrix(jac(t, y))
        kw["jac"] = jj
    edges = [t0] + [s for s in sorted(tstops) if t0 < s < tf] + [tf]
    y = np.array(y0, float)
    msg, success, cur = "ok", True, None
    try:
        for a, b in zip(edges[:-1], edges[1:]):
            cur = cls(f, a, y, b, rtol=rtol, atol=atol, **kw)
            while cur.status == "running":
                m = cur.step()
                if cur.status == "failed":
                    success, msg = False, str(m)
                    break
                st["accepted"] += 1
                st["t_reached"] = cur.t
                if max_wall is not None and time.perf_counter() - wall0 > max_wall:
                    raise WallCap()
            st["nlu"] += getattr(cur, "nlu", 0)
            y = np.array(cur.y, float)
            cur = None
            if not success:
                break
    except WallCap:
        success, msg = False, "DNF: wall-time cap"
        if cur is not None:
            st["nlu"] += getattr(cur, "nlu", 0)
            y = np.array(cur.y, float)
    st["steps"] = st["accepted"]
    st["wall"] = time.perf_counter() - wall0
    return SolveResult(success, msg, st["t_reached"], y, st)
