"""Realistic islands (corrected far field): zero-field energies and TOTAL linear responses (vertex + dipolar) of the
candidates on the 12x4 torus; thresholds from them; direct verification by scanning the deformation."""
import numpy as np, json, sys, time, os
import real_islands as RI
from real_far import full_J2
from cand_response import STATES, NX, NY
names = ["A", "C", "M", "W", "L3p"]; H = {"eps": 0.002, "theta": 0.004, "eta": 0.004}
def energies(d, **kw):
    A = RI.RealArray(NX, NY, d, **kw); J, _, _ = full_J2(A); return {X: float(0.5*STATES[X]@J@STATES[X]/A.L.N) for X in names}
def best(d, key, k):
    ep, em = energies(d, **{key: k}), energies(d, **{key: -k}); e = {X: min(ep[X], em[X]) for X in names}; return min(e, key=e.get)
if sys.argv[1] == "resp":
    out = {}
    for d in [float(x) for x in sys.argv[2].split(",")]:
        t0 = time.time(); rec = {X: dict(E0=e) for X, e in energies(d).items()}
        for key, h in H.items():
            ep, em = energies(d, **{key: h}), energies(d, **{key: -h})
            for X in names: rec[X]["Q_" + key] = abs(ep[X] - em[X])/(2*h)
        out[f"{d:.4f}"] = rec; json.dump(out, open("real_resp_v2.json", "w"), indent=1)
        print(f"d={d}: " + "; ".join(f"{X} Qe {rec[X]['Q_eps']:.0f} Qt {rec[X]['Q_theta']:.0f} Qn {rec[X]['Q_eta']:.0f}" for X in names) + f" [{time.time()-t0:.0f}s]", flush=True)
else:
    R = json.load(open("real_resp_v2.json")); out = {}
    def kstar(dk, X, key):
        ks = [0.0]
        for Y in names:
            if Y == X: continue
            dE, dl = R[dk][X]["E0"] - R[dk][Y]["E0"], R[dk][X]["Q_" + key] - R[dk][Y]["Q_" + key]
            if dE <= 0: continue
            if dl <= 1e-6: return None
            ks.append(dE/dl)
        return max(ks)
    for dk, X, key in [("0.2000", "C", "theta"), ("0.2500", "C", "theta"), ("0.2000", "A", "eps"), ("0.2500", "A", "eps"), ("0.1050", "M", "theta"), ("0.1370", "M", "eta"), ("0.1600", "L3p", "eta"), ("0.1600", "C", "theta"), ("0.2000", "M", "eta")]:
        ks = kstar(dk, X, key)
        if ks is None: print(dk, X, key, "no threshold"); continue
        w = [best(float(dk), key, f*ks) for f in (0.8, 1.2)]; ok = w[0] != X and w[1] == X
        out[f"{dk}_{X}_{key}"] = dict(kstar=ks, below=w[0], above=w[1], ok=bool(ok))
        print(f"d={float(dk)} {X} <- {key}: k* = {ks:.5f}; winner at 0.8 k*: {w[0]}, at 1.2 k*: {w[1]}  {'OK' if ok else 'CHECK'}", flush=True)
    json.dump(out, open("real_verify_v2.json", "w"), indent=1)
