"""Tests: Var P_W, Taylor remainder variances, C vs Python EM, DESPR on an easy informative case, Fisher/CR vs rule."""
import numpy as np
import pytest
import sdde
from models import harvester
from estimators import despr, p05_laplace as L
from theory import fisher as F


def test_c_vs_python_em():
    p = dict(harvester.P05, x0=0.7)
    h, T = 1e-3, 20.0
    dB = sdde.gaussian_increments(p, h, T, seed=3)
    a = sdde.simulate_c(p, h, T, sub=5, dB=dB)
    b = sdde.simulate_py(p, h, T, dB, sub=5)
    for k in 'XYVI':
        assert np.max(np.abs(a[k] - b[k])) < 1e-12
    assert np.max(np.abs(a['dW'] - b['dW'])) < 1e-12
    phi = lambda t: (np.cos(3 * t), -3 * np.sin(3 * t))
    a = sdde.simulate_c(p, h, T, sub=5, dB=dB, phi=phi)
    b = sdde.simulate_py(p, h, T, dB, sub=5, phi=phi)
    assert max(np.max(np.abs(a[k] - b[k])) for k in 'XYVI') < 1e-12


def test_var_PW():
    """Var P_W(t) = sigma^2 t^9/2520, P_W = J^3(t^2 W), W dt = sigma dB (Monte Carlo through the iterated integrals)."""
    sig, t1, n, R = np.sqrt(0.02), 1.0, 400, 6000
    t = np.linspace(0, t1, n + 1)
    rng = np.random.default_rng(0)
    dW = sig * np.sqrt(t1 / n) * rng.standard_normal((R, n))
    vals = np.array([L.noise_column(t, d)[-1] for d in dW])
    ratio = vals.var() / (sig ** 2 * t1 ** 9 / 2520)
    assert abs(ratio - 1) < 0.08  # MC error ~ sqrt(2/R) = 1.8%, quadrature O(1/n)
    assert abs(vals.mean()) < 4 * vals.std() / np.sqrt(R)


@pytest.fixture(scope="module")
def stat_path():
    p = dict(beta=0.5, k1=1.0, sig=1.0, x0=0.0, y0=0.0)
    return p, sdde.simulate(p, 2e-4, 400.0, sub=1, seed=5)


@pytest.mark.parametrize("tau", [0.01, 0.02])
def test_taylor_remainders(stat_path, tau):
    p, r = stat_path
    h = 2e-4
    X, Y = r['X'][5000:], r['Y'][5000:]
    m = int(round(tau / h))
    R1 = X[:-m] - X[m:] + tau * Y[m:]      # X(t-tau) - X(t) + tau Y(t)
    R2 = Y[:-m] - Y[m:]                    # Y(t-tau) - Y(t)
    v1 = np.mean(R1 ** 2) / (p['sig'] ** 2 * tau ** 3 / 3)
    v2 = np.mean(R2 ** 2) / (p['sig'] ** 2 * tau)
    assert 0.9 < v1 < 1.25, v1
    assert 0.9 < v2 < 1.25, v2


def test_taylor_slopes(stat_path):
    p, r = stat_path
    h = 2e-4
    X, Y = r['X'][5000:], r['Y'][5000:]
    taus = np.array([0.004, 0.008, 0.016])
    v1, v2 = [], []
    for tau in taus:
        m = int(round(tau / h))
        v1.append(np.mean((X[:-m] - X[m:] + tau * Y[m:]) ** 2))
        v2.append(np.mean((Y[:-m] - Y[m:]) ** 2))
    s1 = np.polyfit(np.log(taus), np.log(v1), 1)[0]
    s2 = np.polyfit(np.log(taus), np.log(v2), 1)[0]
    assert abs(s1 - 3) < 0.25 and abs(s2 - 1) < 0.15, (s1, s2)


def test_despr_recovers_easy_case():
    p = harvester.EASY
    r = sdde.simulate(p, 1e-3, 3000.0, sub=10, seed=11)
    f = despr.despr(r['X'], r['Y'], None, None, r['Delta'], np.arange(0.2, 3.0, 0.05), np.arange(0.05, 1.2, 0.05),
                    terms=('Y', 'X'))
    assert abs(f['tau1'] - p['tau1']) < 0.1
    assert abs(f['tau2'] - p['tau2']) < 0.1
    assert abs(f['coef']['c1'] - p['c1']) < 0.3
    assert abs(f['coef']['c2'] - p['c2']) < 0.3
    assert abs(f['sigma2_res'] - 1.0) < 0.05


def test_laplace_needs_noise_path():
    """Oracle (with P_W) recovers the non-delay coefficients; the feasible version (without P_W) does not."""
    p = dict(harvester.P05, A=0.1, w=1.0, x0=0.5)
    qt = L.q_true(p)
    r = sdde.simulate(p, 1e-3, 20.0, sub=1, seed=1)
    q_or, _ = L.laplace_fit(r, p, oracle=True)
    q_fe, _ = L.laplace_fit(r, p, oracle=False)
    e_or = np.abs(q_or - qt)[2:] / np.abs(qt[2:])
    e_fe = np.abs(q_fe - qt)[2:] / np.abs(qt[2:])
    assert e_or.max() < 0.1 and e_fe.max() > 0.5


@pytest.mark.skipif(not sdde.have_c(), reason="needs C kernel")
def test_fisher_rule_p05():
    p = harvester.P05
    I, _ = F.fisher_gram(p, ['beta', 'k1', 'k3', 'k5', 'kap', 'th', 'tau1'], T=1e4, seed=2)
    sd = F.cr_sd(I, 500.0)[-1]
    assert abs(sd / F.sd_tau1_rule(500, p['c1'], p['tau1']) - 1) < 0.05


def test_regimes_A1pp_and_B():
    import numpy as np
    from models import harvester, turning
    import sdde
    p = harvester.A1pp
    assert abs(p['sig'] ** 2 - 0.5) < 1e-12 and p['tau1'] == 1.0 and p['tau2'] == 0.2
    r = sdde.simulate(p, 1e-3, 400.0, sub=10, seed=3)
    assert np.isfinite(r['X']).all() and np.abs(r['X']).max() > 0.75
    q = turning.PARAMS_B
    assert q['c1'] == 0.3 and q['k1'] == 1.3 and q['tau1'] != 2 * q['tau2']
    r = sdde.simulate(q, 2e-3, 400.0, sub=10, seed=3)
    assert np.isfinite(r['X']).all() and np.abs(r['X']).max() < 5


def test_despr_mc_driver_smoke():
    import numpy as np
    from experiments.mc_common import one_run
    from models import harvester
    p = harvester.A1pp
    row = one_run((p, 300.0, 5, 1e-3, 10, 100.0, np.arange(0.2, 1.6, 0.1), np.arange(0.05, 0.6, 0.1), ('Y', 'X', 'X3', 'X5', 'V', 'I')))
    assert 'tau1' in row and np.isfinite(row['tau1'])
