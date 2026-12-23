# ci-dynamic-tensor-twin

**Stiff dynamic tensor model of critical infrastructure cyber-resilience with diagonally implicit integration and parallel scenario ensembles** — companion code of a published monograph chapter by I. Nazarova and I. Dorohyi ([doi:10.65237/27-2026-9](https://doi.org/10.65237/27-2026-9)) and of a paper by I. Dorohyi and I. Nazarova (in preparation); see [Citation](#citation).

Code for the D1 experiments (E1–E6): a coupled power-grid / cyber-compromise / resilience-tensor model on
the IEEE 39-bus system (+ water SCADA), own SDIRK/ESDIRK integrators with Newton and Jacobian-free
Newton–Krylov stage solvers, and scenario ensembles.

## Layout

| Path | Content |
|---|---|
| `src/grid.py` | IEEE 39-bus data from pandapower (structure-preserving, lossless), Watts–Strogatz synthetic grids |
| `src/model.py` | coupled model: swing equations + governors + frequency-dependent loads, cyber compromise and adaptive defence, resilience tensor S (3 criteria × 4 subsystems); RHS, analytic sparse Jacobian, FD Jacobian, equilibrium, readouts |
| `src/solvers.py` | own DIRK integrators (SDIRK4 Hairer–Wanner, ESDIRK2 TR-BDF2) with exact tableau verification; stage solvers: simplified Newton (sparse LU), JFNK (GMRES + ILU / no preconditioner), fixed point; embedded error control; dense output; scipy baselines with wall-time cap |
| `src/scenarios.py` | attack scenarios S0–S3 on case39 + water, model factory |
| `src/plotting.py` | figure style, English/Ukrainian label dictionaries; every figure is saved as `<name>_en.png` and `<name>_uk.png` (300 dpi) |
| `src/common.py` | paths (relative to this folder), JSON writer, environment record |
| `experiments/e1_verification.py` | E1 order conditions, convergence orders, Jacobian check, equilibrium drift, spectrum |
| `experiments/e2_monotonicity.py` | E2 static vs corrected risk, loss vs protection, Monte-Carlo monotonicity test |
| `experiments/e3_case_study.py` | E3 case study (24 runs) |
| `experiments/e4_solver_efficiency.py` | E4 solver comparison, ablations, stiffness |
| `experiments/e5_scalability.py`, `experiments/e5b_switching_rule.py` | E5 synthetic grids (incl. scipy BDF/Radau baselines), Newton↔JFNK switching rule, E5 figures |
| `experiments/e6_ensembles.py` | E6 parallel ensembles, risk tensors, asset criticality |
| `experiments/e{1,2,3,4,6}_figures.py` | figures of each experiment; called at the end of the experiment script, or run alone to redraw from `results/` without recomputing |
| `experiments/write_parameters.py` | writes `docs/parameters.md` from the code defaults |
| `docs/` | `parameters.md` (every model parameter: value, unit, meaning, source); `implementation_notes.md` (deviations from the original experiment plan, with reasons and effects) |
| `results/` | outputs (CSV/JSON/NPZ, logs, caches); created on the first run, not part of the repository |
| `figures/` | PNG figures (EN + UK); created on the first run, not part of the repository |

All paths are resolved relative to this folder; scripts can be started from any working directory.

## Installation

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt      # Windows; on Linux/macOS: .venv/bin/python
```

Versions used for the reported results: Python 3.14.6, numpy 2.4.6, scipy 1.18.1, matplotlib 3.11.2,
pandas 2.3.3, pandapower 3.5.6, joblib 1.6.0, psutil 7.2.2 (`requirements.txt`). pandapower is used only to
load the IEEE 39-bus case and to run its AC power flow (no datasets are downloaded).

Hardware of the reported runs: Intel Core i5-9400F (6 cores, no SMT), 16 GB RAM, Windows 10 Pro 19045.
The versions and the date of each run are also stored in every `results/*.json` (`env`).

## Reproduction

Run from this folder (`PY` = the venv interpreter). Single-threaded BLAS is recommended:

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=.venv/Scripts/python          # or .venv/bin/python

$PY experiments/e1_verification.py                # E1
$PY experiments/e2_monotonicity.py 500 3          # E2: 500 Monte-Carlo pairs, 3 worker processes
$PY experiments/e3_case_study.py                  # E3
$PY experiments/e4_solver_efficiency.py           # E4 (timing; wall-time cap 60 s per run, env E4_CAP)
$PY experiments/e5_scalability.py --prepare       # E5 step 1 (untimed, optional): cache grid equilibria
$PY experiments/e5_scalability.py                 # E5 step 2 (timing): one subprocess per (N, k, method)
$PY experiments/e5b_switching_rule.py             # E5 step 3: tables, switching rule, figures
$PY experiments/e6_ensembles.py 256               # E6 (timing): 256 scenarios, w = 1..6 worker processes
$PY experiments/write_parameters.py               # docs/parameters.md
```

- Timing results (E4, E5, E6) are only meaningful on an otherwise idle machine. The reported runs were made on a
  machine shared with another project, so every heavy job was started through a small cooperative lock
  wrapper (`cpu_guard.py`, not part of this repository) in "exclusive" mode for E4–E6 and "shared" mode
  otherwise; the scripts do not depend on it.
- `e5_scalability.py` appends to `results/e5_runs.jsonl` and skips configurations already present
  (resumable); delete that file to rerun from scratch. The equilibrium cache (`results/e5_cache/`) is rebuilt
  automatically when missing. Environment variables `E5_NS`, `E5_KS`, `E5_SKIP`, `E5_METHODS` select a
  subset of grids/methods (default: N = 200, 1000, 2000, 3000, 5000, 20000; k = 4, 8, 16, 32; methods
  SDIRK4-Newton, SDIRK4-JFNK(ILU), SDIRK4-JFNK without preconditioner, and scipy BDF/Radau with the analytic
  sparse Jacobian for N <= 5000).
- Seeds are fixed in the code (inertia draw 39, cyber graph 7, E2 20261211, E5 grids 5, E6 6).

## Notes

- Sparse LU/ILU factorisations use the `MMD_AT_PLUS_A` ordering; JFNK strengthens its ILU adaptively after a
  GMRES failure and stops GMRES at an absolute floor 10x below the Newton tolerance (see
  `docs/implementation_notes.md`).
- E5: runs that hit the wall-time cap are recorded as DNF with the simulated time reached; the "effective
  time" used for the regret of the switching rule is a step-based projection for those runs (column
  `t_eff_is_projection` in `results/e5_runs.csv`); unpreconditioned JFNK is never projected.
- Physical readouts (frequency nadir, line loading) are taken at solver step points, not from the dense output.
- Figures: `$PY experiments/e1_figures.py` (likewise e2, e3, e4, e6; E5 figures come from `e5b_switching_rule.py`)
  redraws a figure set from the saved results. Ukrainian versions use a decimal comma; `src/plotting.py`
  prints a `[uk-check]` line if a UK figure still contains a decimal point or an untranslated word.
- Model parameters, their units and sources: `docs/parameters.md`; deviations from the original experiment plan:
  `docs/implementation_notes.md`.

## Citation

If you use this code, please cite:

* **Solvers, their verification and comparison, the a-priori solver selection, parallel speed-up** (scripts `e1`, `e4`,
  `e5`, `e6`; E1–E4 in the chapter):
  I. Nazarova, I. Dorohyi, "Stiff implicit solvers for a dynamic tensor model of cyber-physical resilience: SDIRK4,
  TR-BDF2 and Jacobian-free Newton–Krylov with a-priori selection", in: *Cross-disciplinary studies in science,
  innovation and social development: Monograph*, vol. 27, Prague: Publishing house Education and Science s.r.o., 2026,
  pp. 99–135. https://doi.org/10.65237/27-2026-9
* **Risk model, monotonicity in protection, attack scenarios, risk ensembles** (scripts `e2`, `e3`, `e6`; E1–E3 in the
  paper):
  I. Dorohyi, I. Nazarova, "Dynamic cyber-physical risk assessment of critical infrastructure with protection-monotone resilience
  tensors and attack-scenario ensembles", manuscript in preparation, 2026 (full reference to be added on publication).

## License

MIT (see `LICENSE`).

---

## Українською

Супровідний код до двох праць:

* розділ монографії (опубліковано): Nazarova I., Dorohyi I. Stiff implicit solvers for a dynamic tensor model of
  cyber-physical resilience: SDIRK4, TR-BDF2 and Jacobian-free Newton–Krylov with a-priori selection //
  Cross-disciplinary studies in science, innovation and social development : monograph. – Prague : Publishing house
  Education and Science s.r.o., 2026. – Vol. 27. – P. 99–135. – DOI: 10.65237/27-2026-9;
* стаття Я. Дорогого та І. Назарової «Динамічне оцінювання кіберфізичного ризику критичної інфраструктури на основі монотонних за
  захистом тензорів резильєнтності та ансамблів сценаріїв атак» (готується до друку).

Склад репозиторію:

* `src/` — зв'язана модель (рівняння коливань енергосистеми IEEE 39-bus з регуляторами, модель поширення
  кіберкомпрометації з адаптивним захистом, тензор резильєнтності S розміром 3 критерії × 4 підсистеми),
  власні інтегратори SDIRK4 / ESDIRK2 (TR-BDF2) з розв'язанням стадійних рівнянь методом Ньютона
  (розріджена LU) або Ньютона–Крилова без явного якобіана (GMRES з ILU), базові методи scipy.
* `experiments/` — експерименти E1–E6: верифікація, монотонність за рівнем захисту, кейс IEEE 39-bus,
  ефективність розв'язувачів, масштабованість і правило вибору Newton/JFNK, паралельні ансамблі сценаріїв.
* `docs/parameters.md` — усі параметри моделі; `docs/implementation_notes.md` — відхилення від початкового
  плану експериментів із поясненнями.

Встановлення: `python -m venv .venv`, далі `pip install -r requirements.txt`; порядок запуску — розділ
«Reproduction» вище. Результати (`results/`) і рисунки (`figures/`, англійською та українською) створюються
під час запуску. Ліцензія MIT.

