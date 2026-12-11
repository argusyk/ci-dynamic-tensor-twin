"""E5 Scalability + Newton<->JFNK switching rule on synthetic Watts-Strogatz grids.

Grids: N in {200, 1000, 2000, 3000, 5000, 20000}, mean degree k in {4, 8, 16, 32}, rewiring 0.1,
~20/80 gen/load split, aggregators (LAA) at 5 % of load buses, campaign t0 = 600 s, 1800 s, horizon 1 h.
Methods: SDIRK4-Newton, SDIRK4-JFNK(ILU), SDIRK4-JFNK(no prec), and as external baselines scipy BDF
and Radau with the analytic sparse Jacobian (N <= 5000 only); rtol 1e-4, atol 1e-7.
Each (N, k, method) runs in a fresh subprocess (peak working set measured with psutil), with a
wall-time cap (DNF recorded with the simulated time reached) and a 3 GB memory watchdog.
Cheap features for the switching rule: n (states), nnz(J)/n, RCM-profile fill estimate of the
grid graph. Rule fitted on log features (decision stump + logistic regression), evaluated by
leave-one-config-out accuracy and regret vs the oracle.

Usage: e5_scalability.py --prepare           (untimed: compute and cache the equilibria; optional)
       e5_scalability.py                     (driver; timings need an otherwise idle machine)
       e5_scalability.py --worker N k method cap
"""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

T_END = 3600.0
RTOL, ATOL = 1e-4, 1e-7
MEM_LIMIT = 3.0 * 2 ** 30
NS = [int(v) for v in os.environ.get("E5_NS", "200,1000,2000,3000,5000,20000").split(",")]
KS = [int(v) for v in os.environ.get("E5_KS", "4,8,16,32").split(",")]
METHODS = os.environ.get("E5_METHODS", "newton,jfnk,jfnk-noprec,scipy-BDF,scipy-Radau").split(",")
CAPS = {"newton": 90.0, "jfnk": 90.0, "jfnk-noprec": 20.0, "scipy-BDF": 90.0, "scipy-Radau": 90.0}
SCIPY_MAX_N = 5000          # external baselines only up to N = 5000
# scale-down (docs/implementation_notes.md): N = 20000 only with k = 4; for k >= 8 the direct-LU equilibrium alone
# exceeds the per-config budget (N = 20000: k = 4 took 175 s for 3 LUs, k = 8 > 15 min, shared machine)
SKIP = {tuple(int(v) for v in item.split(":")) for item in
        os.environ.get("E5_SKIP", "20000:8,20000:16,20000:32").split(",") if item}
SEED = 5
RES_DIR = Path(__file__).resolve().parents[1] / "results"


def rcm_profile_fill(grid):
    """RCM profile of the bus graph -> estimated nnz of a profile (envelope) factor."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import reverse_cuthill_mckee
    n = grid.nb
    A = sp.csr_matrix((np.ones(2 * grid.ne), (np.r_[grid.ei, grid.ej], np.r_[grid.ej, grid.ei])),
                      shape=(n, n)) + sp.identity(n, format="csr")
    perm = reverse_cuthill_mckee(A.tocsr(), symmetric_mode=True)
    P = A[perm][:, perm].tocsr()
    first = np.minimum.reduceat(P.indices, P.indptr[:-1])
    prof = np.sum(np.arange(n) - np.minimum(first, np.arange(n)))
    return int(prof), int(A.nnz)


def worker(N, k, method, cap, prepare=False):
    import psutil
    proc = psutil.Process()

    def watchdog():
        while True:
            if proc.memory_info().rss > MEM_LIMIT:
                print(json.dumps({"N": N, "k": k, "method": method, "status": "DNF-memory"}), flush=True)
                os._exit(3)
            time.sleep(0.2)

    threading.Thread(target=watchdog, daemon=True).start()
    from src import solvers as S
    from src.grid import watts_strogatz_grid
    from src.model import CyberParams, Model, Scenario, build_assets_synthetic
    t_build = time.perf_counter()
    g = watts_strogatz_grid(N, k, seed=SEED)
    cp = CyberParams()
    a = build_assets_synthetic(g, cp, frac_attacked=0.05, seed=SEED)
    tb = np.zeros(a.na)
    tb[a.idx("AGG")] = 1.0
    sc = Scenario("WS", t0=600.0, dur=1800.0, ramp=60.0, tau_c=1.0, theta_bar=tb, p0=0.7)
    m = Model(g, a, sc, cp=cp)
    cache = RES_DIR / "e5_cache" / f"eq_N{N}_k{k}.npy"
    x0 = m.equilibrium(x_start=np.load(cache) if cache.exists() else None)
    if prepare:
        cache.parent.mkdir(exist_ok=True)
        np.save(cache, x0)
        print(json.dumps({"N": N, "k": k, "prepared": True, "eq": m.eq_info,
                          "build_s": time.perf_counter() - t_build}), flush=True)
        return
    J0 = m.jac(0.0, x0)
    t_build = time.perf_counter() - t_build
    prof, nnzA = rcm_profile_fill(g)
    # timing of one f-eval and one Jacobian evaluation (for the cost model)
    t0 = time.perf_counter()
    for _ in range(5):
        m.f(1000.0, x0)
    t_f = (time.perf_counter() - t0) / 5
    t0 = time.perf_counter()
    m.jac(1000.0, x0)
    t_j = time.perf_counter() - t0
    base = proc.memory_info().rss
    stops = [600.0, 660.0, 2400.0, 2460.0]
    if method.startswith("scipy-"):
        r = S.run_scipy_steps(method[6:], m.f, m.jac, 0.0, x0, T_END, RTOL, ATOL, max_wall=cap,
                              tstops=stops)
    else:
        d = S.DIRK(S.sdirk4_hw(), m.f, m.jac, rtol=RTOL, atol=ATOL, solver=method, tstops=stops,
                   max_wall=cap, store=False)
        r = d.solve(0.0, x0, T_END)
    mi = proc.memory_info()
    peak = getattr(mi, "peak_wset", None) or mi.rss
    st = r.stats
    res = {"N": N, "k": k, "method": method, "status": "ok" if r.success else "DNF-time",
           "n": m.n, "nnz_J": int(J0.nnz), "nnz_per_row": J0.nnz / m.n, "ne": m.ne,
           "na": m.na, "ng": m.ng_, "rcm_profile": prof, "nnz_graph": nnzA,
           "est_fill_rcm": (2.0 * prof + m.n) / J0.nnz,
           "t_f_eval_s": t_f, "t_jac_s": t_j, "build_s": t_build,
           "eq_max_abs_f": m.eq_info["max_abs_f"], "eq_newton_its": m.eq_info["newton_its"],
           "wall_s": st["wall"], "t_reached": float(st["t_reached"]),
           "steps": st["steps"], "accepted": st["accepted"], "rej_err": st.get("rej_err"),
           "rej_conv": st.get("rej_conv"), "ilu_breakdown": st.get("ilu_breakdown", 0),
           "ilu_fallback_exact": st.get("ilu_fallback_exact", 0),
           "ilu_escalations": st.get("ilu_escalations", 0), "ilu_fill_final": st.get("ilu_fill_final"),
           "nfev": st["nfev"], "njev": st["njev"], "nlu": st["nlu"], "nilu": st.get("nilu", 0),
           "gmres_its": st.get("gmres_its", 0), "gmres_fail": st.get("gmres_fail", 0),
           "newton_its": st.get("newton_its"),
           "nnz_LU_max": st.get("nnz_LU_max"), "nnz_ILU_max": st.get("nnz_ILU_max"),
           "fill_LU": (st["nnz_LU_max"] / J0.nnz) if st.get("nnz_LU_max") else None,
           "fill_ILU": (st["nnz_ILU_max"] / J0.nnz) if st.get("nnz_ILU_max") else None,
           "peak_wset_MB": peak / 2 ** 20, "base_rss_MB": base / 2 ** 20,
           "peak_minus_base_MB": (peak - base) / 2 ** 20,
           "s_end_min": float(r.y[m.os:].min())}
    print(json.dumps(res), flush=True)


def driver():
    from src.common import RES, save_json, env_info
    py = sys.executable
    me = str(Path(__file__).resolve())
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = env["MKL_NUM_THREADS"] = env["OPENBLAS_NUM_THREADS"] = "1"
    out_path = RES / os.environ.get("E5_OUT", "e5_runs.jsonl")
    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["N"], r["k"], r["method"]))
    info = env_info()
    for N in NS:
        for k in KS:
            if (N, k) in SKIP:
                continue
            for meth in METHODS:
                if (N, k, meth) in done or (meth.startswith("scipy-") and N > SCIPY_MAX_N):
                    continue
                cap = CAPS[meth]
                t0 = time.perf_counter()
                try:
                    p = subprocess.run([py, me, "--worker", str(N), str(k), meth, str(cap)],
                                       capture_output=True, text=True, env=env, timeout=cap + 600)
                    lines = [l for l in p.stdout.splitlines() if l.startswith("{")]
                    res = json.loads(lines[-1]) if lines else {"N": N, "k": k, "method": meth,
                                                               "status": f"error rc={p.returncode}",
                                                               "stderr": p.stderr[-2000:]}
                except subprocess.TimeoutExpired:
                    res = {"N": N, "k": k, "method": meth, "status": "DNF-hard-timeout"}
                res["process_wall_s"] = time.perf_counter() - t0
                with out_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(res) + "\n")
                print(N, k, meth, res.get("status"), f"wall={res.get('wall_s', float('nan')):.2f}",
                      f"t={res.get('t_reached', float('nan'))}", f"fill={res.get('fill_LU')}",
                      f"gm={res.get('gmres_its')}", f"peak={res.get('peak_wset_MB')}", flush=True)
    prev = RES / "e5_settings.json"
    history = []
    if prev.exists():
        old = json.loads(prev.read_text(encoding="utf-8"))
        history = old.get("run_history", [old["env"]] if "env" in old else [])
    history.append({**info, "methods_run": METHODS, "Ns_run": NS})
    save_json({"env": info, "run_history": history,
               "settings": {"Ns": NS, "ks": KS, "skipped_N_k": sorted(SKIP),
                                         "scipy_max_N": SCIPY_MAX_N,
                                         "methods": METHODS, "caps_s": CAPS,
                                         "rtol": RTOL, "atol": ATOL, "horizon_s": T_END,
                                         "mem_limit_GB": MEM_LIMIT / 2 ** 30, "seed": SEED}},
              "e5_settings.json")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], float(sys.argv[5]))
    elif len(sys.argv) > 1 and sys.argv[1] == "--prepare":
        # untimed: compute and cache the unattacked equilibria of all grids (shared mode is fine)
        for N in NS:
            for k in KS:
                if (N, k) not in SKIP:
                    worker(N, k, "newton", 0.0, prepare=True)
    else:
        driver()
