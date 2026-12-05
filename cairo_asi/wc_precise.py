import numpy as np, json, sys, time
import needle; needle.GAP = 0.0; needle.SUBDIV = 8; needle.FIXED_M = True
from cand_response import CairoLattice4
from mu_model import dumbbell_matrix, split_energy
from v2_scan import pool
P = pool(); m = json.load(open("v2_mu.json")); UNIT = 300.3
for d in (0.25, 0.20):
    L = CairoLattice4(12, 12, d); rec = m[f"{d:.4f}"]
    for rc in (30.0, 64.0):
        t0 = time.time(); J, is34 = dumbbell_matrix(L, rec["fS"], rec["fL"], rc=rc); a = split_energy(J, is34, P["W"]) - split_energy(J, is34, P["C"])
        disc = a[1]**2 - 4*a[0]*a[2]; mu0 = -a[1]/(2*a[2]); emin = (a[0] - a[1]**2/(4*a[2]))*UNIT
        print(f"d={d} rc={rc}: W-C = {a[0]:+.6f} {a[1]:+.6f} mu {a[2]:+.6f} mu^2 per spin; vertex at mu0 = {mu0:.3f}, (W-C)(mu0) = {emin:+.3f} K/island; disc {disc:+.2e}; roots {np.round(np.roots(a[::-1]), 3)} [{time.time()-t0:.0f}s]", flush=True)
