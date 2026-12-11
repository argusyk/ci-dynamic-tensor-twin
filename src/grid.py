"""Grid data for the structure-preserving (Bergen-Hill type, lossless) swing model.

Two sources:
  * ``case39_grid()``  - IEEE 39-bus New England system from pandapower ``case39``;
    AC power flow -> |V_i|, Ybus -> K_ij = |V_i||V_j| B_ij (system base 100 MVA).
  * ``watts_strogatz_grid(N, k, seed)`` - synthetic Watts-Strogatz grids for scalability (E5).

All powers are in p.u. on S_base = 100 MVA, angles in rad, frequencies as deviations in rad/s.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

S_BASE = 100.0  # MVA


@dataclass
class GridData:
    name: str
    nb: int                      # number of buses
    ei: np.ndarray               # edge start bus (ne,)
    ej: np.ndarray               # edge end bus (ne,)
    K: np.ndarray                # coupling |Vi||Vj|B_ij [p.u.] (ne,)
    cap: np.ndarray              # branch rating [p.u.] (ne,)
    gen_bus: np.ndarray          # bus of each generator (ng,)
    S_g: np.ndarray              # machine rating [MVA] (ng,)
    P_m: np.ndarray              # mechanical power set-point [p.u.] (ng,)
    P_d: np.ndarray              # demand per bus [p.u.] (nb,)
    V: np.ndarray                # |V| per bus [p.u.] (nb,)
    theta0: np.ndarray           # initial guess for angles [rad] (nb,) (AC PF angles)
    f0: float = 60.0             # nominal frequency [Hz]
    info: dict = field(default_factory=dict)

    @property
    def ng(self) -> int:
        return len(self.gen_bus)

    @property
    def ne(self) -> int:
        return len(self.ei)


def case39_grid() -> GridData:
    """IEEE 39-bus system (pandapower ``case39``), lossless reduction.

    * K_ij = |V_i||V_j| Im(Y_ij) from the pandapower internal Ybus (taps included, series
      resistance and shunt elements of the admittance are neglected -> lossless active-power model).
    * Mechanical power: AC-PF generator outputs scaled by sum(P_d)/sum(P_g) so that the lossless
      model is balanced (synchronous equilibrium with zero frequency deviation).
    * Ratings: lines sqrt(3)*V_kV*max_i_ka, transformers sn_mva; parallel branches summed.
    * Machine rating S_g = max_p_mw / 0.9 (assumed power factor 0.9; case data give no sn_mva).
    """
    import pandapower as pp
    import pandapower.networks as pn

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        net = pn.case39()
        pp.runpp(net, numba=False)
    nb = len(net.bus)
    lookup = net._pd2ppc_lookups["bus"]
    assert np.all(lookup[:nb] == np.arange(nb)), "unexpected bus ordering"
    Y = net._ppc["internal"]["Ybus"].tocoo()
    V = net.res_bus.vm_pu.to_numpy()
    theta0 = np.deg2rad(net.res_bus.va_degree.to_numpy())

    # undirected edges from off-diagonal Ybus entries
    mask = Y.row < Y.col
    ei, ej = Y.row[mask], Y.col[mask]
    B = Y.data[mask].imag
    keep = np.abs(B) > 1e-9
    ei, ej, B = ei[keep], ej[keep], B[keep]
    K = V[ei] * V[ej] * B

    # ratings (MVA -> p.u.)
    rating = {}
    for _, r in net.line.iterrows():
        key = tuple(sorted((int(r.from_bus), int(r.to_bus))))
        vkv = net.bus.vn_kv.at[int(r.from_bus)]
        rating[key] = rating.get(key, 0.0) + np.sqrt(3) * vkv * r.max_i_ka
    for _, r in net.trafo.iterrows():
        key = tuple(sorted((int(r.hv_bus), int(r.lv_bus))))
        rating[key] = rating.get(key, 0.0) + r.sn_mva
    cap = np.array([rating[tuple(sorted((int(a), int(b))))] for a, b in zip(ei, ej)]) / S_BASE

    # generators: gen table + ext_grid
    gen_bus = list(net.gen.bus.astype(int))
    P_g = list(net.res_gen.p_mw)
    S_g = list(net.gen.max_p_mw / 0.9)
    for k, r in net.ext_grid.iterrows():
        gen_bus.append(int(r.bus))
        P_g.append(float(net.res_ext_grid.p_mw.at[k]))
        S_g.append(float(r.max_p_mw) / 0.9)
    order = np.argsort(gen_bus)
    gen_bus = np.array(gen_bus)[order]
    P_g = np.array(P_g)[order]
    S_g = np.array(S_g)[order]

    P_d = np.zeros(nb)
    for _, r in net.load.iterrows():
        P_d[int(r.bus)] += r.p_mw
    scale = P_d.sum() / P_g.sum()
    P_m = P_g * scale / S_BASE
    P_d = P_d / S_BASE

    return GridData(name="case39", nb=nb, ei=ei.astype(np.int64), ej=ej.astype(np.int64), K=K,
                    cap=cap, gen_bus=gen_bus.astype(np.int64), S_g=S_g, P_m=P_m, P_d=P_d, V=V,
                    theta0=theta0, f0=60.0,
                    info={"dispatch_scale": scale, "P_load_MW": P_d.sum() * S_BASE,
                          "P_gen_PF_MW": P_g.sum(), "n_lines": len(net.line),
                          "n_trafos": len(net.trafo)})


def watts_strogatz_grid(N: int, k: int, seed: int = 0, p_rewire: float = 0.1,
                        gen_frac: float = 0.2, max_angle: float = 0.3) -> GridData:
    """Synthetic Watts-Strogatz grid (ring lattice with mean degree k, rewiring prob p_rewire).

    Line susceptances B ~ U[10, 40] p.u., |V| = 1, ratings = 2.5 x base-case |flow| (>= 0.5 p.u.).
    ~gen_frac of buses are generators with ratings S_g ~ U[200, 800] MVA; the remaining buses are
    loads with P_d ~ U[0.5, 1.5] (relative); injections are balanced and then scaled so that the
    largest DC angle difference across a branch equals ``max_angle`` rad (keeps a stable, well
    damped operating point for every (N, k)).
    """
    rng = np.random.default_rng(seed)
    half = k // 2
    # ring lattice
    src, dst = [], []
    for d in range(1, half + 1):
        src.append(np.arange(N))
        dst.append((np.arange(N) + d) % N)
    src = np.concatenate(src)
    dst = np.concatenate(dst)
    # rewire the far end of each edge with prob p_rewire (avoid self loops / duplicates)
    existing = set(zip(np.minimum(src, dst).tolist(), np.maximum(src, dst).tolist()))
    rew = rng.random(len(src)) < p_rewire
    for e in np.nonzero(rew)[0]:
        a, b = int(src[e]), int(dst[e])
        for _ in range(20):
            nb_ = int(rng.integers(N))
            key = (min(a, nb_), max(a, nb_))
            if nb_ != a and key not in existing:
                existing.discard((min(a, b), max(a, b)))
                existing.add(key)
                dst[e] = nb_
                break
    ei = np.minimum(src, dst).astype(np.int64)
    ej = np.maximum(src, dst).astype(np.int64)
    # remove duplicates (if any)
    key = ei * N + ej
    _, idx = np.unique(key, return_index=True)
    ei, ej = ei[idx], ej[idx]
    B = rng.uniform(10.0, 40.0, size=len(ei))

    n_gen = max(2, int(round(gen_frac * N)))
    gen_bus = np.sort(rng.choice(N, size=n_gen, replace=False))
    is_gen = np.zeros(N, bool)
    is_gen[gen_bus] = True
    S_g = rng.uniform(200.0, 800.0, size=n_gen)
    P_d = np.where(is_gen, 0.0, rng.uniform(0.5, 1.5, size=N))
    P_m = S_g / S_g.sum() * P_d.sum()  # balanced, proportional to rating

    # DC power flow to scale the injections
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    ne = len(ei)
    E = sp.csr_matrix((np.r_[np.ones(ne), -np.ones(ne)], (np.r_[np.arange(ne), np.arange(ne)],
                                                         np.r_[ei, ej])), shape=(ne, N))
    L = (E.T @ sp.diags(B) @ E).tocsc()
    Pinj = -P_d.copy()
    Pinj[gen_bus] += P_m
    ref = gen_bus[0]
    keep = np.ones(N, bool)
    keep[ref] = False
    th = np.zeros(N)
    th[keep] = spla.spsolve(L[keep][:, keep].tocsc(), Pinj[keep])
    dmax = np.max(np.abs(th[ei] - th[ej]))
    scale = max_angle / dmax
    P_d *= scale
    P_m *= scale
    th *= scale
    flow = np.abs(B * (th[ei] - th[ej]))
    cap = np.maximum(2.5 * flow, 0.5)
    return GridData(name=f"WS_N{N}_k{k}", nb=N, ei=ei, ej=ej, K=B, cap=cap, gen_bus=gen_bus,
                    S_g=S_g, P_m=P_m, P_d=P_d, V=np.ones(N), theta0=th, f0=50.0,
                    info={"N": N, "k": k, "seed": seed, "p_rewire": p_rewire,
                          "injection_scale": scale, "n_edges": ne})
