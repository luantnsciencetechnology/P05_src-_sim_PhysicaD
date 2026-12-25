"""F4: stationary PDF of X versus ACF / PSD for several tau1 (all else fixed): the one-time PDF is nearly blind to the delay."""
from common import *
import sdde
from models import harvester
from estimators.psd_delay import acf
from scipy.signal import welch


def main(quick, seed=0):
    T = 400.0 if quick else 4000.0
    taus = [0.25, 0.5, 1.0]
    base = harvester.INFO_A2
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    bins = np.linspace(-2, 2, 61); xc = 0.5 * (bins[1:] + bins[:-1])
    pdfs, acfs = [], []
    with Timer():
        for tau, col in zip(taus, (C['blue'], C['orange'], C['green'])):
            p = dict(base, tau1=tau, tau2=0.4 * tau)
            r = sdde.simulate(p, 1e-3, T, sub=10, seed=seed + 1)
            X, D = r['X'][100:], r['Delta']
            pdf = np.histogram(X, bins, density=True)[0]; pdfs.append(pdf)
            ax[0].plot(xc, pdf, color=col, label=f"tau1={tau}")
            a = acf(X, 600); acfs.append(a)
            ax[1].plot(np.arange(601) * D, a, color=col)
            f, S = welch(X - X.mean(), fs=1 / D, nperseg=2 ** 12)
            ax[2].semilogy(f[f < 3], S[f < 3], color=col)
    ax[0].set_title("stationary PDF of X"); ax[0].legend(); ax[0].set_xlabel("x")
    ax[1].set_title("ACF of X"); ax[1].set_xlabel("lag")
    ax[2].set_title("PSD of X"); ax[2].set_xlabel("frequency")
    p0 = dict(base, tau1=taus[0], tau2=0.4 * taus[0])
    r0 = sdde.simulate(p0, 1e-3, T, sub=10, seed=seed + 77)
    floor_pdf = float(np.sum(np.abs(np.histogram(r0['X'][100:], bins, density=True)[0] - pdfs[0])) * (bins[1] - bins[0]))
    floor_acf = float(np.sqrt(np.mean((acf(r0['X'][100:], 600) - acfs[0]) ** 2)))
    d_pdf = [float(np.sum(np.abs(pdfs[i] - pdfs[0])) * (bins[1] - bins[0])) for i in (1, 2)]
    d_acf = [float(np.sqrt(np.mean((acfs[i] - acfs[0]) ** 2))) for i in (1, 2)]
    save(fig, "F4_pdf_vs_acf_psd")
    save_results("e04", dict(taus=taus, L1_pdf_distance_vs_first=d_pdf, rms_acf_distance_vs_first=d_acf, mc_floor_L1_pdf=floor_pdf, mc_floor_rms_acf=floor_acf, T=T,
                                 note="distances relative to tau1=0.25 (tau2=0.4 tau1); floor = same tau1 with a different seed"), quick)
    print("L1 PDF distances", d_pdf, "floor", floor_pdf, "rms ACF distances", d_acf, "floor", floor_acf)


if __name__ == "__main__":
    a = parser(__doc__).parse_args(); main(a.quick, a.seed)
