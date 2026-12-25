# Identifiability and mixed-rate estimation of displacement and velocity delays in stochastic electromechanical oscillators

Simulation and estimation code accompanying the paper (authors: Duc Toan Truong, Thanh Ngo Vo Ke, Cuong Le Quoc, Tran Nhat Luan).
**Citation:** *[placeholder: journal, year, DOI to be filled after acceptance]*.  License: MIT (see `LICENSE`).

## Model (M)
```
dX = Y dt
dY = [ -beta Y - k1 X + k3 X^3 - k5 X^5 - kap V - th I + c1 X(t-tau1) + c2 Y(t-tau2) + u(t) ] dt + sigma dB
dV = (d1 Y - mu1 V) dt,    dI = (d2 Y - mu2 I) dt
```
Sign convention of P05 (Zhang-Shi-Zhang-Jin, Appl. Math. Lett. 184 (2027) 110111): `k3 = 4.5, k5 = 3.5` give a double well.
`models.harvester.P05` holds the parameters of P05 (Tables 1-5); `INFO_A2`, `INFO_A1` are informative regimes selected with the
Fisher bounds; `models.turning` is the 1-DOF regenerative model `x'' + 2 zeta x' + x = k_c[x(t-tau1) - x] + c2 x'(t-tau2) + noise`.

## Layout
| path | content |
|---|---|
| `sdde/` | Euler-Maruyama for SDDEs with history `phi`: C kernel (`sdde.c`, compiled on first use by `_build.py`, gcc `-O3 -march=native`) and a pure-Python reference (`em.py`) |
| `models/` | `harvester` (P05 and informative regimes), `turning`, `duffing2delay` |
| `estimators/` | `despr` (delay-embedded sparse profile regression), `p05_laplace` (P05 Eqs. (24)-(28), oracle and feasible), `km_delayfree`, `langevin_reg` (simplified), `delay_sindy_grid`, `ks_pseudolik`, `psd_delay` |
| `theory/fisher.py` | Girsanov Fisher matrix from a Gram matrix or a path, Cramer-Rao bounds, `T_min` rule |
| `experiments/` | `e01`..`e10`, one script per figure F1-F10; `e11` (DESPR Monte Carlo, regime A1''), `e12` (system B Monte Carlo + baselines M1-M7, extra figure F9b), `e13` (trajectory-averaged Fisher information, Prop. 5 small parameter); `mc_common.py` is the shared MC driver; `--quick` runs a small smoke version |
| `data/` | download helpers only (no data are distributed) |
| `tests/` | pytest suite |

## Install and test
```
pip install -r requirements.txt        # numpy, scipy, matplotlib, pytest; a C compiler (gcc) is used if present
python3 -m pytest -q tests
```
Without a C compiler the package falls back to the Python reference (same equations, much slower, different random numbers).
`numba` is optional and not required (`requirements-optional.txt`).

## Reproducing the figures
```
cd experiments
python3 e01_schematic.py            # F1  systems A, B and sample paths
python3 e02_p05_laplace.py          # F2  P05 Laplace regression: oracle vs feasible
python3 e03_taylor_remainders.py    # F3  Taylor remainders (slopes 3, 1) and O(h) Euler bias
python3 e04_pdf_vs_acf.py           # F4  PDF vs ACF/PSD as tau1 varies
python3 e05_profile.py              # F5  profile deviance of tau1 (smooth) and tau2 (cusp)
python3 e06_error_vs_T.py           # F6  error vs T with Cramer-Rao line
python3 e07_tmin_map.py             # F7  T_min(c1, tau1) map
python3 e08_method_comparison.py    # F8  M1-M7 vs DESPR
python3 e09_turning.py              # F9  turning simulation (no experimental data)
python3 e10_null_test.py            # F10 null test on delay-free simulations
```
Add `--quick` for a smoke test (minutes in total).  Figures are written to `figures/*.eps`, numbers to `results/eXX[_quick].json`.
`./run_all.sh [--quick]` runs the tests and all experiments.  The `--quick` figures are NOT the figures of the paper
(small T, few seeds); use the default (full) mode for those.

## Simulation regimes
| name | definition | purpose |
|---|---|---|
| `harvester.P05` | P05 Tables 1-5, sigma^2 = 0.02 | reproduction (F2, F3), non-identifiability |
| `harvester.A1pp` (A1'') | P05 but c1 = 0.4, c2 = -0.3, tau1 = 1, tau2 = 0.2, sigma^2 = 0.5 | informative regime (Section 6.3 of the paper): about 1850 well switches per T = 2e4, so k3, k5 are identifiable |
| `harvester.INFO_A2` | c1 = 0.6, c2 = -0.4, tau1 = 1, tau2 = 0.4, sigma = 1, beta = 0.5 | F6, F8 |
| `turning.PARAMS_B` (system B) | zeta = 0.05, k_c = 0.3, tau1 = 2.5, tau2 = 0.4, c2 = -0.2, sigma = 0.2 | regenerative turning + delayed damper |

Choice of system B (nondimensional, time in 1/omega_n): the cut is stable (largest real part of the characteristic roots -0.11) because
k_c = 0.3 lies below the first lobe, whose critical gain is 0.65 with the damper and 0.46 without it (D-subdivision, tau1 = 2.5).
tau1 = 60 omega_n/Omega is a mid-range spindle period, tau2 = 0.4 gives tau1 != 2 tau2 and tau1 != tau2 (Section 6.1 of the paper), c2 < 0 is a
velocity-feedback damper, zeta = 0.05 is a typical structural damping ratio and sigma = 0.2 gives sd(x) of about 0.2 (cutting-force noise).
The values are chosen for identifiability and physical plausibility, not fitted to a machine.

## Reproducing the Monte Carlo
```
cd experiments
python3 e13_fisher_avg.py              # A1'' Fisher over 12 paths (T=2e4);  --system B for system B  (needed by e11/e12)
python3 e13_fisher_avg.py --system B
python3 e11_despr_mc_A1pp.py           # 24 seeds, T = 2e3, 5e3, 1e4, 2e4, step Delta = 0.01
python3 e12_turning_mc.py              # system B: 24 seeds, T = 1e3, 2.5e3, 5e3, then M1-M7 at T = 2500
```
Raw results: `results/e11_despr_mc_A1pp.json`, `e12_turning_mc.json`, `e12_baselines.json`, `e13_fisher_*.json`.
Right mode = |tau1_hat - tau1| < 0.3 and |tau2_hat - tau2| < 0.15 (A1''; 0.2 for B); statistics are reported for right-mode seeds and for all seeds.
## Runtime (2 cores, C kernel)
e11 about 12 min, e12 about 1.5 min, e13 about 1 min each, e06 about 8 min, e08 95 s, all other figures under 1 min each.
## Figures
Every `.eps` in `figures/` has a `.png` preview next to it. `epstopdf` and `ghostscript` are NOT installed here, so these PDFs are written by matplotlib
Instead, every figure also has `<name>-eps-converted-to.pdf`, rendered directly by matplotlib from the same figure code (same content as the .eps; not produced by epstopdf).

## Notes and limitations
* Euler bias of the discretised regression is O(Delta); at Delta = 0.01 it dominates sd for large T (e.g. beta at T = 2e4), so Wald coverage falls below 95% (consistent with the condition sqrt(T) Delta -> 0 of Theorem 4 ii).
* The Laplace-Taylor columns of P05 need the unobservable noise integral `P_W`; `laplace_fit(..., oracle=True)` uses it, `oracle=False` is the feasible version.
* `langevin_reg` is a simplified, Markov (X, Y)-only version in the spirit of Callaham et al. (2021), not the authors' code.
* `ks_pseudolik` uses the Euler Gaussian form for a linearised model, not the exact fixed-step form of Kuechler-Soerensen (2013).
* Real-data experiments (turning, Silverbox, UPNA harvester) are not included; `data/` contains download helpers whose URLs must be supplied by the user.
* Closed-form information rules (`theory/fisher.py`) are small-delay asymptotics; with strong drift relative to noise they can deviate (see `results/e07*.json`).
