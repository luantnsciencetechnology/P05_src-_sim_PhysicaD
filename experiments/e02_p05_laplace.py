"""F2: P05 Laplace-Taylor regression, oracle (with noise path P_W) versus feasible (without P_W)."""
from common import *
import sdde
from models import harvester
from estimators import p05_laplace as L


def main(quick, seed=0):
    T, R = (10.0, 4) if quick else (50.0, 20)
    h = 1e-3
    p = dict(harvester.P05, A=0.1, w=1.0, x0=0.5)
    qt = L.q_true(p)
    res = {'oracle': [], 'feasible': []}
    roots = {'oracle': 0, 'feasible': 0}
    with Timer():
        for s in range(R):
            r = sdde.simulate(p, h, T, sub=1, seed=seed * 1000 + s)
            for key, orc in (('oracle', True), ('feasible', False)):
                q, info = L.laplace_fit(r, p, oracle=orc)
                res[key].append(np.abs(q - qt) / np.abs(qt))
                roots[key] += int(len(info['roots']) > 0)
    med = {k: np.median(v, 0) for k, v in res.items()}
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    x = np.arange(8)
    ax[0].bar(x - 0.2, med['oracle'], 0.4, color=C['blue'], label="oracle (uses P_W)")
    ax[0].bar(x + 0.2, med['feasible'], 0.4, color=C['orange'], label="feasible (no P_W)")
    ax[0].set_yscale("log"); ax[0].set_xticks(x); ax[0].set_xticklabels(L.QNAMES, rotation=40, ha="right")
    ax[0].set_ylabel("median relative error"); ax[0].legend(); ax[0].set_title(f"h={h}, T={T}, {R} seeds")
    for k, col in (('oracle', C['blue']), ('feasible', C['orange'])):
        v = np.array(res[k]); ax[1].boxplot(v[:, 2:], positions=np.arange(2, 8) + (-0.18 if k == 'oracle' else 0.18),
                                            widths=0.3, patch_artist=True, boxprops=dict(facecolor=col),
                                            medianprops=dict(color='k'), showfliers=False)
    ax[1].set_yscale("log"); ax[1].set_xticks(np.arange(2, 8)); ax[1].set_xticklabels(L.QNAMES[2:], rotation=40, ha="right")
    ax[1].set_title("non-delay coefficients, spread over seeds")
    save(fig, "F2_p05_oracle_vs_feasible")
    save_results("e02", dict(T=T, R=R, h=h, median_rel_err={k: dict(zip(L.QNAMES, v)) for k, v in med.items()},
                             seeds_with_real_delay_root=roots,
                             note="tau roots assume c1,c2 known as in P05; a-error includes the O(h) Euler bias (E3)"), quick)
    print({k: np.round(v, 4) for k, v in med.items()}, roots)


if __name__ == "__main__":
    a = parser(__doc__).parse_args(); main(a.quick, a.seed)
