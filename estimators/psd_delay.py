"""M4 / M7: heuristic delay estimates from second-order statistics.
 acf_peak_delay: lag of the largest ACF value of x in a lag window (Frank-type 'delay from the autocorrelation peak', M4)
 psd_cepstrum_delay: quefrency of the largest cepstral peak of the Welch PSD (ripple spacing 1/tau in the spectrum, M7)
Both are heuristics; they only react to delays that leave a visible signature (strong gain, small damping)."""
import numpy as np
from scipy.signal import welch, find_peaks


def acf(x, nlag):
    x = x - x.mean()
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    a = np.fft.irfft(f * np.conj(f))[:nlag + 1]
    return a / a[0]


def acf_peak_delay(x, Delta, tau_lo, tau_hi):
    a = acf(x, int(tau_hi / Delta) + 2)
    lo, hi = int(tau_lo / Delta), int(tau_hi / Delta)
    pk, _ = find_peaks(a[lo:hi + 1])
    if len(pk) == 0:
        return float(np.nan)
    j = pk[np.argmax(a[lo:hi + 1][pk])] + lo
    return float(j * Delta)


def psd_cepstrum_delay(x, Delta, tau_lo, tau_hi, nperseg=None):
    nperseg = nperseg or min(len(x) // 4, 2 ** 14)
    f, S = welch(x - x.mean(), fs=1 / Delta, nperseg=nperseg)
    lS = np.log(S + 1e-300)
    lS = lS - np.polyval(np.polyfit(f, lS, 3), f)       # remove smooth envelope
    ceps = np.abs(np.fft.irfft(lS))
    q = np.arange(len(ceps)) * (1.0 / (2 * f[-1]))   # cepstrum sample spacing = 1/(2 f_max) = Delta
    m = (q >= tau_lo) & (q <= tau_hi)
    if not m.any():
        return float(np.nan)
    return float(q[m][np.argmax(ceps[m])])
