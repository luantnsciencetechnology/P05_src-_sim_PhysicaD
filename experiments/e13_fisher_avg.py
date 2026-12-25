"""Fisher information averaged over trajectories at A1'' (and at system B); Proposition 5 small parameter eps' = tau^2 L / sigma^2.
L = sup E|b(r)-b(s)|^2/|r-s| is estimated from sampled paths via the true drift b(t) (delays by interpolation)."""
import sys
from common import *
import sdde
from models import harvester, turning
from theory import fisher as F
from estimators.despr import lag_column
import json


def drift_path(sim, p):
    q = sdde.full_params(p); D = sim['Delta']; X, Y, V, I = [sim[k] for k in 'XYVI']
    k0 = int(np.ceil(max(q['tau1'], q['tau2']) / D)) + 2
    ks = np.arange(k0, len(X))
    b = (-q['beta'] * Y[ks] - q['k1'] * X[ks] + q['k3'] * X[ks] ** 3 - q['k5'] * X[ks] ** 5 - q['kap'] * V[ks] - q['th'] * I[ks]
         + q['c1'] * lag_column(X, q['tau1'], D, ks) + q['c2'] * lag_column(Y, q['tau2'], D, ks))
    return b, D


def L_est(b, D, lags=(1, 2, 5, 20, 50, 100, 200)):
    return [float(np.mean((b[l:] - b[:-l]) ** 2) / (l * D)) for l in lags]


def avg_fisher(p, unknown, T, ntraj, h, sub, burn, seed0, tag):
    Is, Ls, sw = [], [], []
    for s in range(ntraj):
        r = sdde.simulate(p, h, T + burn, sub=sub, seed=seed0 + s)
        n0 = int(burn / r['Delta']); r = {k: (v[n0:] if hasattr(v, '__len__') and len(v) > n0 else v) for k, v in r.items()}
        Is.append(F.fisher_from_path(r, p, unknown))
        b, D = drift_path(r, p); Ls.append(L_est(b, D)); sw.append(int(np.sum(np.abs(np.diff(np.sign(r['X'][np.abs(r['X']) > 0.75]))) > 0)))
    Is = np.array(Is); Im = Is.mean(0)
    cr_each = np.array([F.cr_sd(I, 1.0) for I in Is])
    q = sdde.full_params(p)
    Lm = np.mean(Ls, 0); L = float(Lm.max())  # sup over lags up to 200*Delta
    taumax = max(q['tau1'], q['tau2'])
    out = dict(tag=tag, unknown=unknown, T=T, ntraj=ntraj, I_mean=Im, cr_sd_sqrtT_meanI=dict(zip(unknown, F.cr_sd(Im, 1.0))),
               cr_sd_sqrtT_each_mean=dict(zip(unknown, cr_each.mean(0))), cr_sd_sqrtT_each_sd=dict(zip(unknown, cr_each.std(0, ddof=1))),
               L_lags_1_2_5_20_50_100_200=Lm, L_sup=L, L_lag1=float(Lm[0]), eps_prime_lag1=taumax ** 2 * float(Lm[0]) / q['sig'] ** 2, eps_prime=taumax ** 2 * L / q['sig'] ** 2, eps_prime_tau1=q['tau1'] ** 2 * L / q['sig'] ** 2, switches=sw)
    # rule vs Fisher
    cr_t1 = out['cr_sd_sqrtT_meanI']['tau1']; cr_c1 = out['cr_sd_sqrtT_meanI']['c1']; cr_c2 = out['cr_sd_sqrtT_meanI']['c2']
    t1, t2, c1, c2 = q['tau1'], q['tau2'], q['c1'], q['c2']; D_ = t1 - t2
    rule = dict(tau1=1 / np.sqrt(c1 ** 2 * t1 * F.psi(t2 / t1)), c1=np.sqrt(12 / (t2 ** 3 + D_ ** 3)),
                c2=1 / np.sqrt(t2 - t2 ** 2 / t1 - 3 * t2 ** 2 * D_ ** 2 / t1 ** 3))
    out['rule_sd_sqrtT'] = rule
    out['rule_over_fisher'] = dict(tau1=rule['tau1'] / cr_t1, c1=rule['c1'] / cr_c1, c2=rule['c2'] / cr_c2)
    return out


if __name__ == "__main__":
    ap = parser(__doc__); ap.add_argument("--system", default="A"); a = ap.parse_args()
    unk = ['beta', 'k1', 'k3', 'k5', 'kap', 'th', 'c1', 'c2', 'tau1']
    if a.system == "A":
        p = dict(harvester.P05, c1=0.4, c2=-0.3, tau1=1.0, tau2=0.2, sig=float(np.sqrt(0.5)), x0=1.0)
        res = avg_fisher(p, unk, 5e3 if a.quick else 2e4, 3 if a.quick else 12, 1e-3, 5, 200.0, 7000, "A1pp")
        name = "e13_fisher_A1pp"
    else:
        p = turning.PARAMS_B
        unk = ['beta', 'k1', 'c1', 'c2', 'tau1']
        res = avg_fisher(p, unk, 2e3 if a.quick else 1e4, 3 if a.quick else 12, 2e-3, 5, 100.0, 7100, "B")
        name = "e13_fisher_B"
    res['regime'] = p
    save_results(name, res, a.quick)
    for k in ('tag', 'cr_sd_sqrtT_meanI', 'cr_sd_sqrtT_each_mean', 'cr_sd_sqrtT_each_sd', 'L_lags_1_2_5_20_50_100_200', 'L_sup', 'eps_prime_lag1', 'eps_prime', 'eps_prime_tau1', 'rule_sd_sqrtT', 'rule_over_fisher', 'switches'):
        print(k, res[k])
