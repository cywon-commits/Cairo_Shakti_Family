"""Deformation thresholds for realistic islands with the corrected (finite-length) far field.
Zero-field energies: v2_real.json (12x12); vertex-level responses: real_islands_scan.json."""
import json, numpy as np
from cand_response import CairoLattice4
E = json.load(open("v2_real.json")); R = json.load(open("real_islands_scan.json")); names = ["A", "C", "M", "W", "L3p"]; out = {}
def threshold(e, lam, X):
    ks = [0.0]
    for Y in names:
        if Y == X: continue
        dE, dl = e[X] - e[Y], lam[X] - lam[Y]
        if dE <= 0: continue
        if dl <= 1e-3*max(abs(lam[X]), abs(lam[Y])) + 1e-6: return None
        ks.append(dE/dl)
    return max(ks)
for dk in sorted(E, key=float):
    d = float(dk); e = {X: E[dk]["E"][X] for X in names}; gs = min(e, key=e.get); lam = R[dk]["lam"]
    ref = CairoLattice4(2, 2, d); is34 = np.array([ref.vtype[ref.edges[q]].sum() == 7 for q in range(ref.N)]); scale = 472/ref.elen[is34].mean()
    rec = dict(gs=gs, dE={X: e[X] - e[gs] for X in names}, thr={})
    msg = f"d={d:.3f} mu={E[dk]['mu']:.2f} GS {gs:3s} | " + ", ".join(f"{X} {e[X]-e[gs]:+.1f}" for X in names if X != gs) + " K |"
    for X, key in (("A", "eps"), ("C", "theta"), ("M", "theta"), ("M", "eta"), ("L3p", "eta")):
        if X == gs: continue
        k = threshold(e, lam[key], X); rec["thr"][f"{X}_{key}"] = k
        if k is None: continue
        u = f"{k/2*np.sqrt(2)*scale:.1f} nm" if key == "eps" else (f"{np.degrees(k):.2f} deg" if key == "theta" else f"{k*100:.1f}%")
        msg += f" {X}<-{key}: {u};"
    out[dk] = rec; print(msg)
json.dump(out, open("real_thresholds_v2.json", "w"), indent=1)
