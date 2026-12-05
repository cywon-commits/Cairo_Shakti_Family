"""N4: scale-free comparison with Saccone et al. (PRMaterials 3, 104402), Fig. 4(d),(e).
For each lattice parameter c the full Ising model (all islands, single-island Metropolis, 8x8 cells) is equilibrated on a
temperature grid.  ONE number per c -- the temperature T_f at which the type-II/type-I ratio of four-island vertices
matches the measurement -- then predicts, without further input, the type-III fraction and the three-island A:B:C
populations.  All temperatures are in units of the model energy scale (prop. to (Ms t)^2), so T_A/T_f is scale-free.
Measured values were read from the published figure (uncertainties = reading error and plotted error bars)."""
import numpy as np, json, sys, time, itertools
from saccone_geometry import SacconeArray, coupling_matrices, K_PER_EV
from cairo_asi import anneal
from real_far import full_J2
from plot_phases import tile
MEAS = {376: dict(I=(97.5, 3), II=(2, 1), III=(0.5, 0.5), A=(44.5, 2), B=(53.5, 3), C=(2, 1)),
        450: dict(I=(86, 4), II=(10, 2), III=(4, 1), A=(49, 3), B=(50.5, 3), C=(1, 1)),
        500: dict(I=(65, 2), II=(21, 1), III=(14.5, 1.5), A=(55.5, 3), B=(45, 2.5), C=(0, 0.5)),
        600: dict(I=(53.5, 1.5), II=(31.5, 1.5), III=(15, 1.5), A=(40, 2), B=(60, 3.5), C=(0, 0.5))}
n = 8; out = {}
for c in [int(x) for x in sys.argv[1].split(",")]:
    t0 = time.time(); Arr = SacconeArray(n, n, float(c), nl=16, nw=3); L = Arr.L
    Jl, J = coupling_matrices(Arr); Jl *= K_PER_EV; J *= K_PER_EV
    J2, le, mom = full_J2(Arr)                                           # finite-length far field (check of the selection energy)
    sA = tile(np.load("scan3_min_d0.1372.npy")[0], 4, 2, n); sC = tile(np.load("scan3_min_d0.2500.npy")[0], 4, 2, n)
    dAC = [float(0.5*(sA@M@sA - sC@M@sC)/L.N) for M in (J, J2)]
    # vertex level tables
    tabs = {}
    for z in (3, 4):
        vs = np.where(L.vtype == z)[0]; ks = np.array([[k for k, _ in L.incidence[v]] for v in vs]); k0 = ks[0]
        en = {cf: sum(Jl[k0[x], k0[y]]*cf[x]*cf[y] for x, y in itertools.combinations(range(z), 2)) for cf in itertools.product([-1, 1], repeat=z)}
        lv = sorted(set(np.round(list(en.values()), 2))); tabs[z] = (ks, lv)
    def pops(s):
        res = {}
        for z in (3, 4):
            ks, lv = tabs[z]; sv = s[ks]; e = np.zeros(len(ks))
            for x, y in itertools.combinations(range(z), 2): e += Jl[ks[:, x], ks[:, y]]*sv[:, x]*sv[:, y]
            idx = np.array([int(np.argmin(np.abs(np.array(lv) - q))) for q in e]); res[z] = np.bincount(idx, minlength=len(lv))/len(ks)
        return np.concatenate([res[4][:4], res[3][:3]])
    Ts = np.geomspace(500, 5000, 16); rows = []; s = np.random.default_rng(c).choice([-1., 1.], L.N)
    for iT, T in enumerate(Ts[::-1]):
        s, _ = anneal(J, s, T, T, 1500, 11 + iT); acc = []
        for b in range(150): s, _ = anneal(J, s, T, T, 20, 500 + 37*iT + b); acc.append(pops(s))
        rows.append((float(T), np.mean(acc, 0)))
    rows = rows[::-1]; T = np.array([r[0] for r in rows]); P = np.array([r[1] for r in rows]); m = MEAS[c]
    def T_at(ratio):   # temperature where II/I equals ratio (log-linear interpolation)
        y = np.log(P[:, 1]/np.maximum(P[:, 0], 1e-12)); return float(np.exp(np.interp(np.log(ratio), y, np.log(T))))
    r0 = m["II"][0]/m["I"][0]; rlo = max(m["II"][0] - m["II"][1], 0.3)/(m["I"][0] + 0.5*m["I"][1]); rhi = (m["II"][0] + m["II"][1])/(m["I"][0] - 0.5*m["I"][1])
    Tf, Tlo, Thi = T_at(r0), T_at(rlo), T_at(rhi)
    pred = np.array([np.exp(np.interp(np.log(Tf), np.log(T), np.log(np.maximum(P[:, q], 1e-6)))) for q in range(7)])*100
    lev3, lev4 = tabs[3][1], tabs[4][1]
    out[c] = dict(Tf=Tf, Tf_range=[Tlo, Thi], pred=dict(zip(["I", "II", "III", "IV", "A", "B", "C"], pred.tolist())), z3_levels=[float(x - lev3[0]) for x in lev3], z4_levels=[float(x - lev4[0]) for x in lev4],
                  EA_minus_EC_point_far=dAC[0], EA_minus_EC_needle_far=dAC[1], grid=[(float(t), p.tolist()) for t, p in rows])
    print(f"c={c}: z4 levels {np.round(np.array(lev4) - lev4[0])} K, z3 levels {np.round(np.array(lev3) - lev3[0])} K; E_A - E_C = {dAC[0]:+.1f} (point far) / {dAC[1]:+.1f} (needle far) K/island")
    print(f"   T_f = {Tf:.0f} K (range {Tlo:.0f}-{Thi:.0f}) from II/I = {r0:.3f}")
    print("   predicted vs measured (%): " + ", ".join(f"{k} {pred[q]:.1f} / {m[k][0]}+-{m[k][1]}" for q, k in ((2, "III"), (4, "A"), (5, "B"), (6, "C"))) + f"  [{time.time()-t0:.0f}s]", flush=True)
    json.dump({str(k): v for k, v in out.items()}, open("n4_saccone.json", "w"), indent=1)
