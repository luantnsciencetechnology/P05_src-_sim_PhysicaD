"""Shared helpers for the experiment scripts (each experiment = one figure of the paper)."""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import warnings
warnings.simplefilter("ignore", RuntimeWarning)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG_DIR = os.path.join(ROOT, "figures")
RES_DIR = os.path.join(ROOT, "results")
# bright, saturated colours (no transparency: EPS has no alpha)
C = dict(blue="#00A5E3", orange="#FF6F00", green="#00C853", pink="#E91E63", violet="#7C4DFF", yellow="#FFC400",
         red="#FF1744", teal="#00BFA5", grey="#6D6D6D")
CYCLE = [C['blue'], C['orange'], C['green'], C['pink'], C['violet'], C['yellow'], C['teal'], C['red']]
plt.rcParams.update({"axes.prop_cycle": matplotlib.cycler(color=CYCLE), "font.size": 9, "axes.grid": True,
                     "grid.color": "#D0D0D0", "grid.linewidth": 0.5, "lines.linewidth": 1.6,
                     "figure.dpi": 100, "legend.framealpha": 1.0, "savefig.dpi": 200, "ps.fonttype": 42, "pdf.fonttype": 42})


def parser(desc=""):
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--quick", action="store_true", help="small T / few seeds (smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--replot", action="store_true", help="redraw from saved full-mode results JSON (no recomputation)")
    return ap


def save(fig, name):
    from matplotlib.ticker import NullFormatter
    for ax_ in fig.axes:
        for axis in (ax_.xaxis,):
            if axis.get_scale() == "log":
                axis.set_minor_formatter(NullFormatter())
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, name + ".eps")
    fig.savefig(path, format="eps", bbox_inches="tight")
    fig.savefig(path[:-4] + "-eps-converted-to.pdf", format="pdf", bbox_inches="tight")   # matplotlib-rendered stand-in for epstopdf
    fig.savefig(path[:-4] + ".png", format="png", bbox_inches="tight", dpi=110)   # preview only
    plt.close(fig)
    print("saved", path)
    return path


def save_results(name, d, quick):
    os.makedirs(RES_DIR, exist_ok=True)
    d = dict(d, quick=bool(quick))
    path = os.path.join(RES_DIR, name + ("_quick" if quick else "") + ".json")
    with open(path, "w") as f:
        json.dump(d, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    return path


class Timer:
    def __enter__(self):
        self.t = time.time()
        return self

    def __exit__(self, *a):
        self.dt = time.time() - self.t
        print(f"[time] {self.dt:.1f}s")
