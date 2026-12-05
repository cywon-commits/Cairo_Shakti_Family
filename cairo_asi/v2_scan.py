"""Zero-field energies of the enlarged candidate pool on a 12x12 torus with finite-length far fields.
ideal:  thin needles filling the edges; sub-dipoles for centre distance < 6a, exact two-charge needles beyond (to 64a).
real:   stadium islands with fixed gaps; sub-dipoles < 2.5a, effective two-charge needles beyond (to 24a)  [real_far.py].
mu:     pure two-charge needles with the realistic effective lengths, split into SS, LS, LL sums (E = SS + mu LS + mu^2 LL).
Usage: python v2_scan.py ideal|real|mu d1,d2,..."""
import numpy as np, json, sys, time, os
import needle; needle.GAP = 0.0; needle.SUBDIV = 8; needle.FIXED_M = True
from cand_response import CairoLattice4
n = 12
def pool():
    P = {}
    v = np.load("n2_variants_n12.npz"); ren = {"A": "A", "C": "C", "M": "M", "W": "W", "L3p": "L3p", "W_v1": "WA", "W_v3": "W2"}
    for k, lab in ren.items(): P[lab] = v[k]
    ax = np.load("n2_axial_n12.npz")
    for k in ax.files:
        if k.startswith("X"): P[k] = ax[k]
    return P
def far_dumbbell(L, r0, rc):
    is34 = np.array([L.vtype[L.edges[k]].sum() == 7 for k in range(L.N)]); a = L.elen[is34].mean()
    C = L.epos/a; m = L.edir; box = L.box/a; ell = L.elen/a; N = L.N; J = np.zeros((N, N))
    ends = [C + 0.5*ell[:, None]*m, C - 0.5*ell[:, None]*m]; q = [np.ones(N), -np.ones(N)]            # moment = length -> charge 1
    nx, ny = int(np.ceil(rc/box[0])) + 1, int(np.ceil(rc/box[1])) + 1
    for sx in range(-nx, nx + 1):
        for sy in range(-ny, ny + 1):
            sh = np.array([sx, sy])*box; dc = np.linalg.norm(C[None, :, :] - C[:, None, :] + sh, axis=2); ok = (dc >= r0) & (dc < rc)
            if not ok.any(): continue
            v = np.zeros((N, N))
            for x in range(2):
                for y in range(2): v += q[x][:, None]*q[y][None, :]/np.linalg.norm(ends[y][None, :, :] - ends[x][:, None, :] + sh, axis=2).clip(1e-9)
            J += np.where(ok, v, 0.0)
    np.fill_diagonal(J, 0.0); return J
if __name__ == "__main__":
    model = sys.argv[1]; P = pool(); fn = f"v2_{model}.json"
    out = json.load(open(fn)) if os.path.exists(fn) else {}
    for d in [float(x) for x in sys.argv[2].split(",")]:
        t0 = time.time(); key = f"{d:.4f}"
        if model == "ideal":
            from hybrid_coupling import hybrid_coupling
            L = CairoLattice4(n, n, d); J = hybrid_coupling(L, 6.0, r0=6.0) + far_dumbbell(L, 6.0, 64.0)
            out[key] = {k: float(0.5*s@J@s/L.N) for k, s in P.items()}
        elif model == "real":
            from real_islands import RealArray
            from real_far import full_J2
            A = RealArray(n, n, d); J, le, mom = full_J2(A); is34 = A.is34
            out[key] = dict(E={k: float(0.5*s@J@s/A.L.N) for k, s in P.items()}, mu=float(mom[~is34].mean()/mom[is34].mean()),
                            fS=float(le[is34].mean()/A.L.elen[is34].mean()*A.L.elen[is34].mean()/ (A.L.elen[is34].mean())), le_S=float(le[is34].mean()), le_L=float(le[~is34].mean()))
        elif model == "mu":
            from real_islands import RealArray
            from mu_model import dumbbell_matrix, point_matrix, split_energy
            A4 = RealArray(2, 2, d); idx = [np.where(A4.own == k)[0] for k in range(A4.L.N)]
            C = np.array([A4.P[i].mean(0) for i in idx]); le = np.array([np.sqrt(12*np.mean(((A4.P[i] - C[k])@A4.L.edir[k])**2)) for k, i in enumerate(idx)])/(472e-9)
            el = A4.L.elen/A4.L.elen[A4.is34].mean(); fS = float((le/el)[A4.is34].mean()); fL = float((le/el)[~A4.is34].mean())
            L = CairoLattice4(n, n, d); rec = dict(fS=fS, fL=fL)
            for tag, (J, is34) in (("needle", dumbbell_matrix(L, fS, fL, rc=30.0)), ("point", point_matrix(L, rc=30.0))):
                rec[tag] = {k: split_energy(J, is34, s).tolist() for k, s in P.items()}
            out[key] = rec
        json.dump(out, open(fn, "w"), indent=1); print(f"{model} d={d} done [{time.time()-t0:.0f}s]", flush=True)
