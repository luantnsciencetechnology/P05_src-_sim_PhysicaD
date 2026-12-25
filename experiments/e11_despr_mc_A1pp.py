"""E11: DESPR Monte Carlo at regime A1'' (harvester.A1pp: c1=0.4, c2=-0.3, tau1=1, tau2=0.2, sigma^2=0.5, other parameters as P05).
Reports bias, sd, sd/CR (CR from e13 Fisher average), coverage and the fraction of seeds in the right mode (tau1 within 0.3 and tau2 within 0.15)."""
import json, sys
from common import *
from mc_common import run_mc, print_table
from models import harvester

if __name__ == "__main__":
    ap = parser(__doc__); ap.add_argument("--R", type=int, default=24); ap.add_argument("--sub", type=int, default=10); ap.add_argument("--Ts", type=str, default="2000,5000,10000,20000"); ap.add_argument("--name", type=str, default="e11_despr_mc_A1pp"); a = ap.parse_args()
    p = harvester.A1pp
    cr = json.load(open(os.path.join(RES_DIR, "e13_fisher_A1pp.json")))['cr_sd_sqrtT_meanI']
    Ts = [500, 1000] if a.quick else [int(x) for x in a.Ts.split(",")]
    R = 3 if a.quick else a.R
    g1 = np.arange(0.1, 1.6, 0.04); g2 = np.arange(0.04, 0.6, 0.04)
    res = run_mc(a.name + ("_quick" if a.quick else ""), p, Ts, R, 1e-3, a.sub, 200.0, g1, g2,
                 ('Y', 'X', 'X3', 'X5', 'V', 'I'), cr, 0.3, 0.15, seed0=11 * 10 ** 6, nproc=2)
    for T in Ts:
        print_table(res, T)
