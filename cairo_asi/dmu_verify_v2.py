"""Realistic-island checks of the (d, mu) diagram with the corrected far field: mu tuned through the WIDTH of the long
islands (lengths and gaps fixed), full candidate pool on 12x12; compared with the finite-length two-charge model."""
import numpy as np, json, sys, time
import real_islands as RI
from real_far import full_J2
from cand_response import CairoLattice4
from v2_scan import pool
P = pool(); M = json.load(open("v2_mu.json")); out = {}
def canon(k): return "C" if k == "X0" else k
for arg in sys.argv[1:]:
    ds, mus = arg.split(":"); d = float(ds); rec = M[f"{d:.4f}"]; S = {k: np.array(v) for k, v in rec["needle"].items()}
    ref = CairoLattice4(2, 2, d); is34 = np.array([ref.vtype[ref.edges[k]].sum() == 7 for k in range(ref.N)]); sc = 472/ref.elen[is34].mean()
    Lp = ref.elen[~is34].mean()*sc - 2*RI.GP; aS = (300 - 100)*100 + np.pi*50**2; c2 = 1 - np.pi/4
    for mu in [float(x) for x in mus.split(",")]:
        t0 = time.time(); w = (Lp - np.sqrt(Lp*Lp - 4*c2*mu*aS))/(2*c2); RI.WID_L = w
        A = RI.RealArray(12, 12, d); J, le, mom = full_J2(A); RI.WID_L = None
        e = {k: float(0.5*s@J@s/A.L.N) for k, s in P.items()}; order = sorted(e, key=e.get); win = canon(order[0])
        nxt = next(k for k in order[1:] if canon(k) != win)
        mw = canon(min(S, key=lambda k: S[k]@np.array([1, mu, mu*mu])))
        out[f"{d}_{mu}"] = dict(d=d, mu=mu, width=w, winner=win, margin=e[nxt] - e[order[0]], next=canon(nxt), model=mw)
        print(f"d={d} mu={mu:.2f} (long-island width {w:.0f} nm): realistic {win} (next {canon(nxt)} +{e[nxt]-e[order[0]]:.2f} K) | finite-length model {mw} {'OK' if mw == win else 'DIFF'} [{time.time()-t0:.0f}s]", flush=True)
        json.dump(out, open("dmu_verify_v2.json", "w"), indent=1)
