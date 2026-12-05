"""N3: unbiased ground-state searches by manifold annealing, compared with the best state of the enlarged candidate pool.
12x4 torus (long schedule, many seeds) and 12x12 torus (pool of ~70 crystals).  Realistic islands use the corrected
far field; mu is tuned through the width of the long islands (lengths fixed).
Usage: python n3_search.py NAME   (see PTS)"""
import numpy as np, json, sys, time, os
import needle; needle.GAP = 0.0; needle.SUBDIV = 8; needle.FIXED_M = True
from manifold_mc2 import mc_arrays, mc
from hybrid_coupling import local_needle_coupling, hybrid_coupling
from cand_response import CairoLattice4, STATES
from v2_scan import pool, far_dumbbell
PTS = {"R1": ("real", 0.105, None), "R2": ("real", 0.153, None), "R3": ("real", 0.17, None), "R4": ("real", 0.20, None), "R5": ("real", 0.25, None),
       "R6": ("real", 0.155, 0.8), "R7": ("real", 0.20, 4.2), "R8": ("real", 0.20, 1.0), "R9": ("real", 0.16, 1.3),
       "I1": ("ideal", 0.150, None), "I2": ("ideal", 0.153, None), "I3": ("ideal", 0.145, None), "I4": ("ideal", 0.20, None)}
name = sys.argv[1]; model, d, mu = PTS[name]
def build(nx, ny):
    L = CairoLattice4(nx, ny, d)
    if model == "ideal": return L, hybrid_coupling(L, 6.0, r0=6.0) + far_dumbbell(L, 6.0, 64.0), None
    import real_islands as RI
    from real_far import full_J2
    if mu is not None:
        ref = CairoLattice4(2, 2, d); is34 = np.array([ref.vtype[ref.edges[k]].sum() == 7 for k in range(ref.N)]); sc = 472/ref.elen[is34].mean()
        Lp = ref.elen[~is34].mean()*sc - 2*RI.GP; aS = (300 - 100)*100 + np.pi*50**2; c2 = 1 - np.pi/4
        RI.WID_L = (Lp - np.sqrt(Lp*Lp - 4*c2*mu*aS))/(2*c2)
    A = RI.RealArray(nx, ny, d); J, le, mom = full_J2(A); RI.WID_L = None
    return A.L, J, float(mom[~A.is34].mean()/mom[A.is34].mean())
Tsched = (0.5, 0.002) if model == "ideal" else (150.0, 0.5)
fn = "n3_search.json"; res = json.load(open(fn)) if os.path.exists(fn) else {}; rec = dict(model=model, d=d)
LONG = os.environ.get("LONG")
for (nx, ny, seeds, ntemp, nsw) in (((12, 4, 6, 150, 800),) if LONG else ((12, 4, 8, 60, 200), (12, 12, 3, 40, 120))):
    t0 = time.time(); L, J, mu_act = build(nx, ny); arr = mc_arrays(L); Jl0 = local_needle_coupling(CairoLattice4(nx, ny, d))
    cands = {k: v for k, v in STATES.items()} if ny == 4 else pool()
    ec = {k: float(0.5*s@J@s/L.N) for k, s in cands.items()}; best = min(ec, key=ec.get); runs = []
    for sd in range(seeds):
        s = cands["C"].copy(); s, _, _ = mc(s, J, Jl0, *arr, Tsched[0]*4, Tsched[0]*4, 300, 1000 + sd)
        for T in np.geomspace(Tsched[0], Tsched[1], ntemp): s, _, _ = mc(s, J, Jl0, *arr, T, T, nsw, int(7919*sd + 1e4*T) % 2**31)
        e = float(0.5*s@J@s/L.N); runs.append(e - ec[best])
        if e < ec[best] - 1e-9*abs(ec[best]) - 1e-12: np.save(f"n3_lower_{name}_{nx}x{ny}_s{sd}.npy", s)
    order = sorted(ec, key=ec.get)[:3]
    rec[f"{nx}x{ny}"] = dict(best=best, runner_up=[(k, ec[k] - ec[best]) for k in order[1:]], runs=runs, mu=mu_act)
    print(f"{name} {model} d={d} mu={mu_act} {nx}x{ny}: best candidate {best} (next: " + ", ".join(f"{k} {ec[k]-ec[best]:+.4g}" for k in order[1:]) + f"); annealed E - best: " + " ".join(f"{x:+.4g}" for x in runs) + f"  [{time.time()-t0:.0f}s]", flush=True)
res[name + ("_long" if LONG else "")] = rec; json.dump(res, open(fn, "w"), indent=1)
