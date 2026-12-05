"""N2b: axial (row-stacked) wall crystals of the basketweave family, built on the chessboard.
Segments: B(ox, h, t) = basketweave band of h rows with x-offset ox and block-type parity t;  H(p) = one row of
horizontal dominoes with phase p.  All sequences with period dividing 24 rows (12x12 Cairo torus), times the four
chessboard shifts, are converted to spins and classified by their point-dipole (SS, LS, LL) sums."""
import numpy as np, json, itertools, time
import needle; needle.GAP = 0.0; needle.SUBDIV = 8; needle.FIXED_M = True
from cairo_asi import CairoLattice
from hybrid_coupling import local_needle_coupling
from dimer_map import DimerMap
from chess_torus import torus_coords, dimers_from_map
from dimer_inverse import spins_from_dimers, vertex_tables
from mu_model import point_matrix, split_energy
n = 12; M = 2*n; d = 0.20
L = CairoLattice(n, n, d=d); Jl = local_needle_coupling(L); D = DimerMap(L, Jl); xy = torus_coords(L, D, n); tabs = vertex_tables(L, Jl)
def build(segs):
    P = sum(s[2] if s[0] == "B" else 1 for s in segs)
    if M % P: return None
    g = np.empty((M, M), dtype=object); y = 0
    while y < M:
        for s in segs:
            if s[0] == "H":
                for x in range(M): g[x, y] = "r" if (x + s[1]) % 2 == 0 else "l"
                y += 1
            else:
                _, ox, h, t = s
                for jj in range(h//2):
                    for x in range(M):
                        i = ((x - ox) % M)//2; left = (x - ox) % 2 == 0
                        if (i + jj + t) % 2 == 0: g[x, y] = g[x, y + 1] = "r" if left else "l"      # two stacked horizontal dominoes
                        else: g[x, y] = "u"; g[x, y + 1] = "d"                                       # two vertical dominoes side by side
                    y += 2
    return g
J, is34 = point_matrix(L, rc=30.0)
known = {k: tuple(np.round(split_energy(J, is34, v), 6)) for k, v in np.load("n2_variants_n12.npz").items()}
keep = {"A": "A", "C": "C", "M": "M", "W": "W", "L3p": "L3p", "W_v1": "WA", "W_v3": "W2"}; inv = {known[k]: v for k, v in keep.items()}
eC = np.array(known["C"]); classes = {}; t0 = time.time(); tot = 0
templates = []
for h1, h2 in ((2, 2), (2, 4), (4, 4)):
    for ox2, t1, t2 in itertools.product((0, 1), repeat=3):
        templates.append([("B", 0, h1, t1), ("B", ox2, h2, t2)])
        for p1, p2 in itertools.product((0, 1), repeat=2):
            templates.append([("B", 0, h1, t1), ("H", p1), ("B", ox2, h2, t2), ("H", p2)])
        for p1 in (0, 1): templates.append([("B", 0, h1, t1), ("H", p1)])
for segs in templates:
    g0 = build(segs)
    if g0 is None: continue
    for sx, sy in itertools.product((0, 1), repeat=2):
        g = np.roll(np.roll(g0, sx, axis=0), sy, axis=1); s = spins_from_dimers(L, Jl, dimers_from_map(D, xy, g, n), tabs); tot += 1
        if s is None: continue
        sig = tuple(np.round(split_energy(J, is34, s), 6))
        if sig not in classes: classes[sig] = dict(segs=segs, shift=(sx, sy), state=s, count=0)
        classes[sig]["count"] += 1
print(f"{tot} patterns -> {len(classes)} classes [{time.time()-t0:.0f}s]; per-spin sums relative to C at d = {d}; E at mu = 1, 2, 3")
out = {}
for q, (sig, c) in enumerate(sorted(classes.items(), key=lambda kv: (kv[0][0] - eC[0]) + 2*(kv[0][1] - eC[1]) + 4*(kv[0][2] - eC[2]))):
    de = np.array(sig) - eC; lab = inv.get(sig, f"X{q}")
    desc = " ".join(f"B{s[1]}h{s[2]}t{s[3]}" if s[0] == "B" else f"H{s[1]}" for s in c["segs"])
    print(f"  {lab:4s} [{desc}] shift {c['shift']} x{c['count']}: dSS {de[0]:+.5f} dLS {de[1]:+.5f} dLL {de[2]:+.5f} | " + ", ".join(f"{de[0]+m*de[1]+m*m*de[2]:+.5f}" for m in (1, 2, 3)))
    out[lab] = c["state"]
np.savez("n2_axial_n12.npz", **out)
