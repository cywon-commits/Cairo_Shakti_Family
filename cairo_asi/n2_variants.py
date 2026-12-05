"""N2: close the candidate list under the symmetries of the chessboard that are NOT symmetries of the Cairo lattice.
Every dimer covering is a manifold state, so each candidate pattern, shifted by (0|1, 0|1) chessboard units and/or
transformed by the 8 point operations, is again a manifold state; operations outside the Cairo space group give new
crystals (e.g. W shifted by one unit = dense A|A' wall crystal).  Variants are classified by their (SS, LS, LL)
point-dipole sums on a 12x12 torus; one representative per class is stored."""
import numpy as np, json, sys, itertools
import needle; needle.GAP = 0.0; needle.SUBDIV = 8; needle.FIXED_M = True
from cairo_asi import CairoLattice
from hybrid_coupling import local_needle_coupling
from dimer_map import DimerMap
from chess_torus import torus_coords, direction_map, dimers_from_map
from dimer_inverse import spins_from_dimers, vertex_tables
from mu_model import point_matrix, split_energy
n = 12; M = 2*n; d = 0.20
L = CairoLattice(n, n, d=d); Jl = local_needle_coupling(L); D = DimerMap(L, Jl); xy = torus_coords(L, D, n); tabs = vertex_tables(L, Jl)
info = json.load(open("candidates.json"))
def tile(s0, cx, cy):
    t = np.empty(n*n*10)
    for i in range(n):
        for j in range(n): t[(i*n + j)*10:(i*n + j)*10 + 10] = s0[((i % cx)*cy + (j % cy))*10:((i % cx)*cy + (j % cy))*10 + 10]
    return t
ROT = {"r": "u", "u": "l", "l": "d", "d": "r"}; MIR = {"r": "l", "l": "r", "u": "u", "d": "d"}
def transform(g, rot, mir, sx, sy):
    h = g
    if mir:
        h2 = np.empty_like(h)
        for x in range(M):
            for y in range(M): h2[(-x) % M, y] = MIR[h[x, y]]
        h = h2
    for _ in range(rot):
        h2 = np.empty_like(h)
        for x in range(M):
            for y in range(M): h2[(-y) % M, x] = ROT[h[x, y]]
        h = h2
    return np.roll(np.roll(h, sx, axis=0), sy, axis=1)
J, is34 = point_matrix(L, rc=30.0)
classes = {}; rows = []
for name in ("A", "C", "M", "W", "L3p"):
    s0 = tile(np.load(f"cand_{name}.npy"), info[name]["px"], info[name]["py"]); g = direction_map(L, D, s0, xy, n)
    assert not np.any(g == "?")
    for rot, mir, sx, sy in itertools.product(range(4), (0, 1), (0, 1), (0, 1)):
        s = spins_from_dimers(L, Jl, dimers_from_map(D, xy, transform(g, rot, mir, sx, sy), n), tabs)
        if s is None: rows.append((name, rot, mir, sx, sy, None)); continue
        sig = tuple(np.round(split_energy(J, is34, s), 7))
        if sig not in classes: classes[sig] = dict(parent=name, op=(rot, mir, sx, sy), state=s, count=0)
        classes[sig]["count"] += 1
print("variants that are not manifold states:", sum(r[-1] is None for r in rows))
ref = {name: tuple(np.round(split_energy(J, is34, tile(np.load(f"cand_{name}.npy"), info[name]["px"], info[name]["py"])), 7)) for name in ("A", "C", "M", "W", "L3p")}
inv = {v: k for k, v in ref.items()}; eC = np.array(ref["C"]); out = {}
print(f"distinct classes (d = {d}, per-spin point sums relative to C; E at mu = 1, 2, 3):")
for sig, c in sorted(classes.items(), key=lambda kv: kv[1]["parent"]):
    known = inv.get(sig); de = np.array(sig) - eC; label = known or f"{c['parent']}~{len([k for k in out if k.startswith(c['parent']+'~')])+1}"
    print(f"  {label:7s} from {c['parent']:3s} op(rot,mir,sx,sy)={c['op']} x{c['count']:2d}: dSS {de[0]:+.5f} dLS {de[1]:+.5f} dLL {de[2]:+.5f} | " + ", ".join(f"{de[0]+m*de[1]+m*m*de[2]:+.5f}" for m in (1, 2, 3)))
    out[label] = c["state"]
np.savez("n2_variants_n12.npz", **{k.replace("~", "_v"): v for k, v in out.items()})
