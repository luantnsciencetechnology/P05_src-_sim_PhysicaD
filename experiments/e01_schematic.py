"""F1: schematic of systems A (harvester) and B (regenerative turning with delayed damper) + sample paths."""
from common import *
import sdde
from models import harvester, turning
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def box(ax, xy, w, h, text, col):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.02", fc=col, ec="k", lw=1))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=9)


def arrow(ax, a, b, txt=None, col="k", rad=0.0, dx=0.0, dy=0.07):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10, color=col, lw=1.3,
                                 connectionstyle=f"arc3,rad={rad}"))
    if txt:
        ax.text((a[0] + b[0]) / 2 + dx, (a[1] + b[1]) / 2 + dy, txt, fontsize=9, ha="center", color=col)


def main(quick):
    T = 40.0 if quick else 200.0
    fig = plt.figure(figsize=(10, 6))
    axA = fig.add_axes([0.02, 0.55, 0.46, 0.42]); axB = fig.add_axes([0.52, 0.55, 0.46, 0.42])
    for ax in (axA, axB):
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    axA.set_title("A: harvester, model (M)")
    box(axA, (0.05, 0.55), 0.28, 0.3, "mass (X, Y)\nX' = Y", C['blue'])
    box(axA, (0.55, 0.55), 0.35, 0.3, "circuit  V, I\nV'=d1 Y-mu1 V\nI'=d2 Y-mu2 I", C['yellow'])
    box(axA, (0.05, 0.08), 0.35, 0.22, "delays\nc1 X(t-tau1), c2 Y(t-tau2)", C['green'])
    box(axA, (0.6, 0.08), 0.3, 0.22, "noise sigma dB\nforcing u(t)", C['pink'])
    arrow(axA, (0.33, 0.7), (0.55, 0.7), "Y"); arrow(axA, (0.55, 0.62), (0.33, 0.62))
    arrow(axA, (0.2, 0.3), (0.2, 0.55)); arrow(axA, (0.12, 0.55), (0.12, 0.3), "(X, Y)", rad=0.0, dx=-0.1, dy=0.0)
    arrow(axA, (0.6, 0.19), (0.25, 0.5), rad=0.2)
    axB.set_title("B: regenerative turning + delayed damper")
    box(axB, (0.05, 0.5), 0.3, 0.3, "tool/workpiece\nx''+2 zeta x'+x", C['blue'])
    box(axB, (0.55, 0.5), 0.35, 0.3, "chip-thickness delay\nk_c[x(t-tau1)-x(t)]\ntau1 = 60/Omega", C['orange'])
    box(axB, (0.3, 0.08), 0.4, 0.22, "active damper  c2 x'(t-tau2)\n+ cutting noise sigma", C['green'])
    arrow(axB, (0.35, 0.68), (0.55, 0.68), "x"); arrow(axB, (0.55, 0.58), (0.35, 0.58), "force")
    arrow(axB, (0.5, 0.3), (0.25, 0.5), rad=0.2)
    ax1 = fig.add_axes([0.07, 0.08, 0.40, 0.33]); ax2 = fig.add_axes([0.57, 0.08, 0.40, 0.33])
    with Timer():
        r = sdde.simulate(harvester.A1pp, 1e-3, T, sub=10, seed=1)
        ax1.plot(r['t'], r['X'], color=C['blue'], label="X"); ax1.plot(r['t'], r['Y'], color=C['orange'], lw=0.8, label="Y")
        ax1.set_xlabel("t"); ax1.legend(loc="upper right"); ax1.set_title("sample path, regime A1''")
        r = turning.simulate(turning.PARAMS_B, h=2e-3, T=T * 3, sub=10, seed=1)
        ax2.plot(r['t'], r['X'], color=C['violet']); ax2.set_xlabel("t"); ax2.set_title("sample path, system B (stable cut)")
    save(fig, "F1_schematic")
    save_results("e01", dict(note="schematic and sample paths only"), quick)


if __name__ == "__main__":
    main(parser(__doc__).parse_args().quick)
