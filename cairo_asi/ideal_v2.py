"""Ideal-needle model with an exact far field (v2): sub-dipoles for centre distance < 6a, two-charge needles beyond.
Recomputes on the common 12x4 torus (i) zero-field energies and total linear responses of the candidates and
(ii) exact energies at finite deformations (63 points), now including L3'.
Usage: python ideal_v2.py resp|verify d1,d2,..."""
import numpy as np, json, sys, time, os
import needle; needle.GAP = 0.0; needle.SUBDIV = 8; needle.FIXED_M = True
from hybrid_coupling import hybrid_coupling
from cand_response import CairoLattice4, STATES, NX, NY
from v2_scan import far_dumbbell
names = ["A", "C", "M", "W", "L3p"]
def ideal_J(L): return hybrid_coupling(L, 6.0, r0=6.0) + far_dumbbell(L, 6.0, 64.0)
def energies(L): J = ideal_J(L); return {X: float(0.5*STATES[X]@J@STATES[X]/L.N) for X in names}
H = {"eps": 0.002, "theta": 0.01, "eta": 0.004}; VALS = {"eps": [0.002, 0.005, 0.01], "theta": [0.01, 0.02, 0.04], "eta": [0.002, 0.004, 0.008]}
mode = sys.argv[1]; fn = f"ideal_v2_{mode}.json"; out = json.load(open(fn)) if os.path.exists(fn) else {}
for d in [float(x) for x in sys.argv[2].split(",")]:
    t0 = time.time()
    if mode == "resp":
        rec = {X: dict(E0=e) for X, e in energies(CairoLattice4(NX, NY, d)).items()}
        for key, h in H.items():
            ep, em = energies(CairoLattice4(NX, NY, d, **{key: h})), energies(CairoLattice4(NX, NY, d, **{key: -h}))
            for X in names: rec[X]["Q_" + key] = abs(ep[X] - em[X])/(2*h)
        out[f"{d:.4f}"] = rec
    else:
        for key, vals in VALS.items():
            for k in vals:
                ep, em = energies(CairoLattice4(NX, NY, d, **{key: k})), energies(CairoLattice4(NX, NY, d, **{key: -k}))
                ex = {X: min(ep[X], em[X]) for X in names}; srt = sorted(ex.values())
                out[f"{d}_{key}_{k}"] = dict(exact=ex, winner=min(ex, key=ex.get), margin=srt[1] - srt[0])
    json.dump(out, open(fn, "w"), indent=1); print(f"{mode} d={d} [{time.time()-t0:.0f}s]", flush=True)
