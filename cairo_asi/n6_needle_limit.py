"""N6: what lifts the degeneracy of the layered (tau) family?  Nearest-chain coupling J1(mu) for two-charge needles of
reduced length f (f = 1: needles filling the edges; f -> 0: point dipoles), d = 1/4 and others."""
import numpy as np, itertools, sys, json
import needle; needle.GAP = 0.0; needle.SUBDIV = 8; needle.FIXED_M = True
from cairo_asi import CairoLattice
from mu_model import point_matrix, dumbbell_matrix, split_energy
from n1_chern import tau_state
n = 12; out = {}
for d in [float(x) for x in sys.argv[1].split(",")]:
    L = CairoLattice(n, n, d=d); is34 = np.array([L.vtype[L.edges[k]].sum() == 7 for k in range(L.N)])
    ratio = L.elen[~is34].mean()/L.elen[is34].mean()
    C = tau_state((1,)*6, n); W = tau_state((1, -1)*3, n)
    print(f"d={d}: length ratio b/a = {ratio:.3f}; partner spins identical in C and W: {np.array_equal(C[~is34], W[~is34])}; z3-z4 spins differing: {int((C[is34] != W[is34]).sum())} of {int(is34.sum())}")
    rec = {}
    for f in (0.999, 0.95, 0.9, 0.8, 0.6, 0.3, 0.0):
        J, _ = point_matrix(L, rc=30.0) if f == 0.0 else dumbbell_matrix(L, f, f, rc=30.0)
        dW = (split_energy(J, is34, W) - split_energy(J, is34, C))*L.N/(n*6)/(-2)        # J1 per chain per cell: E_W - E_C = -2 J1 per bond
        a_, b_, c_ = dW; disc = b_*b_ - 4*a_*c_; roots = sorted(np.roots([c_, b_, a_]).real) if disc >= 0 else [round(-b_/(2*c_), 3)]
        rec[f] = [a_, b_, c_]
        print(f"   f={f:5.3f}: J1(mu) = {a_:+.5f} {b_:+.5f} mu {c_:+.5f} mu^2 | J1(b/a) = {a_+b_*ratio+c_*ratio**2:+.6f} | J1(3) = {a_+3*b_+9*c_:+.5f} | zeros/minimum at mu = {np.round(roots, 3)} (disc {disc:+.1e})", flush=True)
    out[d] = rec
json.dump({str(k): {str(f): v for f, v in r.items()} for k, r in out.items()}, open("n6_needle_limit.json", "w"), indent=1)
