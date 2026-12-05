import numpy as np, sys, time
import needle; needle.GAP = 0.0; needle.SUBDIV = 8; needle.FIXED_M = True
from cand_response import CairoLattice4, STATES, names, NX, NY
from hybrid_coupling import hybrid_coupling
for d in [float(x) for x in sys.argv[1].split(",")]:
    L = CairoLattice4(NX, NY, d)
    for r0 in (6.0, 12.0):
        t0 = time.time(); J = hybrid_coupling(L, 64.0, r0=r0); e = {X: 0.5*STATES[X]@J@STATES[X]/L.N for X in names}; m = e["C"]
        print(f"ideal d={d} r0={r0}: E - E_C (1e-3): " + ", ".join(f"{X} {(e[X]-m)*1e3:+.3f}" for X in names if X != "C") + f" [{time.time()-t0:.0f}s]", flush=True)
