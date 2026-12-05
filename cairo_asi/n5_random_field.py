"""N5: fabrication variations as random fields.  By the vertex identity the energy of a domino depends on the gap
Delta (unhappy - happy) of the z3 vertex it heals, so local variations of the island geometry act as a random potential
for dominoes, i.e. a random field for the plateau (clock) variable.  Sensitivities of Delta to the partner-island length
(gap g_P), the z3-z4 island length (gap g_34), the island width and the pair spacing d, for realistic islands."""
import numpy as np, itertools, json
import real_islands as RI
def gap(d, **kw):
    old = {k: getattr(RI, k) for k in kw}
    for k, v in kw.items(): setattr(RI, k, v)
    A = RI.RealArray(4, 2, d); Jl = RI.vertex_J(A); L = A.L
    for k, v in old.items(): setattr(RI, k, v)
    v3 = np.where(L.vtype == 3)[0][0]; ks = [k for k, _ in L.incidence[v3]]
    t = sorted(set(np.round([sum(Jl[ks[x], ks[y]]*c[x]*c[y] for x, y in itertools.combinations(range(3), 2)) for c in itertools.product([-1, 1], repeat=3)], 3)))
    return t[1] - t[0]
E = json.load(open("v2_real.json")); out = {}
for d in (0.105, 0.137, 0.17, 0.20, 0.25):
    D0 = gap(d); h = 2.0
    sGP = (gap(d, GP=RI.GP + h/2) - gap(d, GP=RI.GP - h/2))/h              # K per nm of partner-island end gap (island shorter by 2 nm per nm of gap)
    sG34 = (gap(d, G34=RI.G34 + h/2) - gap(d, G34=RI.G34 - h/2))/h
    sW = (gap(d, WID=RI.WID + h/2) - gap(d, WID=RI.WID - h/2))/h
    from cand_response import CairoLattice4
    ref = CairoLattice4(2, 2, d); is34 = np.array([ref.vtype[ref.edges[k]].sum() == 7 for k in range(ref.N)]); sc = 472/ref.elen[is34].mean()
    sd = (gap(d + 5e-4) - gap(d - 5e-4))/1e-3/(2*np.sqrt(2)*sc)             # K per nm of partner-pair spacing b (fixed gaps)
    e = E[f"{d:.4f}"]["E"]; gs = min(("A", "C", "W", "M", "L3p"), key=lambda k: e[k])
    wallAA = (e["WA"] - e["A"])*20; wallCC = (e["W"] - e["C"])*20
    sens = np.sqrt(sGP**2 + sG34**2 + sW**2 + sd**2)
    out[d] = dict(gap=D0, dGP=sGP, dG34=sG34, dW=sW, db=sd, rms_per_nm=sens, wall_AA=wallAA, wall_CC=wallCC, gs=gs)
    print(f"d={d}: Delta = {D0:.0f} K; dDelta per nm: partner gap {sGP:+.1f}, z3-z4 gap {sG34:+.1f}, width {sW:+.1f}, pair spacing {sd:+.1f} -> rms {sens:.1f} K/nm"
          f" | GS {gs}; wall energies per wall cell: A|A' {wallAA:+.0f} K, C|C' {wallCC:+.0f} K", flush=True)
json.dump({str(k): v for k, v in out.items()}, open("n5_random_field.json", "w"), indent=1)
