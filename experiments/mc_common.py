"""Monte Carlo driver for DESPR (used by e11 for regime A1'' and e12 for system B).

For each T and seed: simulate (C kernel, fine step h, sampled every `sub`), discard a burn-in, run DESPR on a delay grid
(+ zoom refinement), record estimates, standard errors, profile CI of tau1, and the profile deviance at the true delays.
Summary: bias, sd, sd/CR (CR from Fisher information averaged over trajectories), Wald/profile coverage, and the
fraction of seeds in the 'right mode' (|tau1_hat-tau1| < tol1 and |tau2_hat-tau2| < tol2).  Results are dumped to JSON
after every T.
"""
import json
import os
import time
from multiprocessing import Pool

import numpy as np

import sdde
from estimators import despr

NAMES = ['beta', 'k1', 'k3', 'k5', 'kap', 'th', 'c1', 'c2']


def one_run(args):
    p, T, seed, h, sub, burn, g1, g2, terms = args
    r = sdde.simulate(p, h, T + burn, sub=sub, seed=seed, phi=None)
    n0 = int(round(burn / r['Delta']))
    X, Y, V, I = [r[k][n0:] for k in 'XYVI']
    D = r['Delta']
    t0 = time.time()
    f = despr.despr(X, Y, V, I, D, g1, g2, terms=terms)
    # profile deviance at the grid points closest to the truth (diagnostic for multimodality)
    i = int(np.argmin(np.abs(g1 - p['tau1']))); j = int(np.argmin(np.abs(g2 - p['tau2'])))
    rss = f['profile']
    dev_true = float((rss[i, j] - np.nanmin(rss)) * D / f['sigma2_res'])
    sw = int(np.sum(np.abs(np.diff(np.sign(X[np.abs(X) > 0.75]))) > 0)) if np.abs(X).max() > 0.75 else 0
    return dict(seed=seed, tau1=f['tau1'], tau2=f['tau2'], coef={k: float(v) for k, v in f['coef'].items()},
                se={k: float(v) for k, v in f['se'].items()}, ci_tau1=f['ci_tau1'], sigma2_res=f['sigma2_res'],
                sigma2_qv=f['sigma2_qv'], dev_true=dev_true, switches=sw, maxabsX=float(np.abs(X).max()),
                active=f['active'], sec=time.time() - t0)


def summarize(rows, p, cr, tol1, tol2, T):
    out = {}
    tau1 = np.array([r['tau1'] for r in rows]); tau2 = np.array([r['tau2'] for r in rows])
    mode = (np.abs(tau1 - p['tau1']) < tol1) & (np.abs(tau2 - p['tau2']) < tol2)
    out['n'] = len(rows); out['right_mode'] = int(mode.sum()); out['frac_right_mode'] = float(mode.mean())
    out['switches_mean'] = float(np.mean([r['switches'] for r in rows]))
    out['switches_min'] = int(np.min([r['switches'] for r in rows]))
    out['dev_true_median'] = float(np.median([r['dev_true'] for r in rows]))
    names = [k for k in NAMES if k in rows[0]['coef'] and k in p or k in ('c1', 'c2')]
    names = [k for k in NAMES if k in rows[0]['coef']]
    truth = dict(sdde.full_params(p))
    table = {}
    for sel_name, sel in (('in_mode', mode), ('all', np.ones(len(rows), bool))):
        if sel.sum() < 2:
            continue
        tab = {}
        for k in names + ['tau1', 'tau2']:
            if k in ('tau1', 'tau2'):
                est = np.array([r[k] for r in rows])[sel]
            else:
                est = np.array([r['coef'][k] for r in rows])[sel]
            tr = truth[k]
            e = dict(truth=tr, bias=float(est.mean() - tr), sd=float(est.std(ddof=1)),
                     rmse=float(np.sqrt(np.mean((est - tr) ** 2))))
            if k in cr:
                e['CR'] = float(cr[k] / np.sqrt(T)); e['sd_over_CR'] = e['sd'] / e['CR']; e['rmse_over_CR'] = e['rmse'] / e['CR']
            if k not in ('tau1', 'tau2'):
                se = np.array([r['se'][k] for r in rows])[sel]
                e['cover95_wald'] = float(np.mean(np.abs(est - tr) <= 1.96 * se)); e['mean_se_over_sd'] = float(se.mean() / est.std(ddof=1))
            if k == 'tau1':
                ci = [r['ci_tau1'] for r in rows]
                cs = [c is not None and c[0] <= truth['tau1'] <= c[1] for c, s in zip(ci, sel) if s]
                e['cover95_profile'] = float(np.mean(cs))
            if k == 'tau2':
                e['c2sq_T_rmse'] = float(truth['c2'] ** 2 * T * e['rmse'])
            tab[k] = e
        table[sel_name] = tab
    out['table'] = table
    return out


def run_mc(name, p, Ts, R, h, sub, burn, g1, g2, terms, cr, tol1, tol2, seed0=0, nproc=2, extra=None):
    res = dict(name=name, regime=p, h=h, Delta=h * sub, burn=burn, R=R, tol1=tol1, tol2=tol2, grid1=[g1[0], g1[-1], float(g1[1] - g1[0])],
               grid2=[g2[0], g2[-1], float(g2[1] - g2[0])], cr_sd_sqrtT=cr, terms=list(terms), runs={}, summary={}, extra=extra)
    with Pool(nproc) as pool:
        for T in Ts:
            t0 = time.time()
            args = [(p, T, seed0 + 100003 * int(T) + s, h, sub, burn, g1, g2, terms) for s in range(R)]
            rows = pool.map(one_run, args)
            res['runs'][str(T)] = rows
            res['summary'][str(T)] = summarize(rows, p, cr, tol1, tol2, T)
            res['summary'][str(T)]['wall_s'] = time.time() - t0
            print(f"[{name}] T={T}: right mode {res['summary'][str(T)]['right_mode']}/{R}, wall {time.time()-t0:.0f}s", flush=True)
            with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", f"{name}.json"), "w") as f:
                json.dump(res, f, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    return res


def print_table(res, T, which='in_mode'):
    tab = res['summary'][str(T)]['table'].get(which, {})
    print(f"T={T} [{which}] right_mode={res['summary'][str(T)]['right_mode']}/{res['R']}")
    print(f"{'par':6s} {'truth':>8s} {'bias':>9s} {'sd':>8s} {'CR':>8s} {'sd/CR':>6s} {'cov':>5s}")
    for k, e in tab.items():
        print(f"{k:6s} {e['truth']:8.3f} {e['bias']:9.4f} {e['sd']:8.4f} {e.get('CR', float('nan')):8.4f} "
              f"{e.get('sd_over_CR', float('nan')):6.2f} {e.get('cover95_wald', e.get('cover95_profile', float('nan'))):5.2f}")
