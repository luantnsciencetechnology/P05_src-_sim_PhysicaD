"""M6: Euler Gaussian pseudo-likelihood for the LINEARISED model  dY = (-beta Y - k X + c1 X(t-tau1) + c2 Y(t-tau2)) dt + sig dB
(after Kuechler-Soerensen, Bernoulli 19 (2013), who treat affine SDDEs with a fixed sampling step; here we use the Euler form,
sigma^2 profiled out: loglik = -(N/2) log(RSS/N)).  Returns the profile pseudo-loglik over (tau1, tau2) and LR intervals."""
import numpy as np
from scipy.stats import chi2
from .despr import profile_grid, despr


def ks_pseudolik(X, Y, Delta, tau1_grid, tau2_grid=None, level=0.95):
    rss, N = profile_grid(X, Y, None, None, Delta, tau1_grid, tau2_grid, terms=('Y', 'X'))
    ll = -0.5 * N * np.log(rss / N)
    i, j = np.unravel_index(np.nanargmax(ll), ll.shape)
    g1 = np.asarray(tau1_grid)
    prof1 = np.nanmax(ll, axis=1)
    ok = 2 * (prof1.max() - prof1) <= chi2.ppf(level, 1)
    return dict(tau1=float(g1[i]), tau2=None if tau2_grid is None else float(np.asarray(tau2_grid)[j]),
                loglik=ll, ci_tau1=(float(g1[ok].min()), float(g1[ok].max())))
