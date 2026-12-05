"""Direct check of realistic-island deformation thresholds (corrected far field): full energies of the candidates on the
deformed 12x4 lattice at 0.7 and 1.3 times the predicted threshold k* = Delta E / lambda."""
import numpy as np, json, time
import real_islands as RI
from real_far import full_J2
from cand_response import STATES, NX, NY
T = json.load(open("real_thresholds_v2.json")); names = ["A", "C", "M", "W", "L3p"]; out = {}
CASES = [("0.2000", "C", "theta"), ("0.2500", "C", "theta"), ("0.2000", "A", "eps"), ("0.2500", "A", "eps"), ("0.1050", "M", "theta"), ("0.1370", "M", "eta"), ("0.1600", "L3p", "eta"), ("0.1600", "C", "theta")]
for dk, X, key in CASES:
    d = float(dk); ks = T[dk]["thr"][f"{X}_{key}"]; row = []
    for fac in (0.7, 1.3):
        e = {}
        for sg in (1, -1):
            A = RI.RealArray(NX, NY, d, **{key: sg*fac*ks}); J, _, _ = full_J2(A)
            for Y in names: e[Y] = min(e.get(Y, 1e99), float(0.5*STATES[Y]@J@STATES[Y]/A.L.N))
        row.append(min(e, key=e.get))
    out[f"{dk}_{X}_{key}"] = dict(kstar=ks, below=row[0], above=row[1], ok=(row[0] != X and row[1] == X))
    print(f"d={d} {X} <- {key}: k* = {ks:.5f}; winner at 0.7 k*: {row[0]}, at 1.3 k*: {row[1]}  {'OK' if out[f'{dk}_{X}_{key}']['ok'] else 'CHECK'}", flush=True)
json.dump(out, open("real_verify_v2.json", "w"), indent=1)
