"""Realistic-island couplings with a finite-length far field.
coupling_matrices() in saccone_geometry.py treats pairs beyond near_a (2.5 a) as POINT dipoles.  Wall energies come
entirely from such pairs, where the finite island length still matters (long islands: l/2r up to 0.35).  Here pairs
beyond near_a are two-charge needles (dumbbells) whose pole separation l_e reproduces the island's axial second moment,
l_e^2 = 12 <x^2> (exact through octupole order; the island width enters only at order (w/r)^2 < 1%)."""
import numpy as np
from saccone_geometry import MU0, E_CH, K_PER_EV
from real_islands import A_NM
def full_J2(A, rc_a=24.0, near_a=2.5, far="dumbbell"):
    L = A.L; N = L.N; a = A_NM*1e-9; idx = [np.where(A.own == k)[0] for k in range(N)]
    C = np.array([A.P[i].mean(0) for i in idx]); m = L.edir; mom = np.array([A.w[i].sum() for i in idx])
    le = np.array([np.sqrt(12*np.mean(((A.P[i] - C[k])@m[k])**2)) for k, i in enumerate(idx)])
    ends = [C + 0.5*le[:, None]*m, C - 0.5*le[:, None]*m]; q = [mom/le, -mom/le]
    box = A.box; J = np.zeros((N, N)); eye = np.eye(N, dtype=bool); mm = m@m.T
    nix = int(np.ceil(rc_a*a/box[0])) + 1; niy = int(np.ceil(rc_a*a/box[1])) + 1
    for sx in range(-nix, nix + 1):
        for sy in range(-niy, niy + 1):
            sh = np.array([sx, sy])*box; r = C[None, :, :] - C[:, None, :] + sh; dd = np.linalg.norm(r, axis=2)
            farm = (dd >= near_a*a) & (dd < rc_a*a) & ~eye
            if farm.any():
                if far == "point":
                    mi = np.einsum('id,ijd->ij', m, r); mj = np.einsum('jd,ijd->ij', m, r)
                    with np.errstate(divide='ignore', invalid='ignore'): v = (mm - 3*mi*mj/dd**2)/dd**3*mom[:, None]*mom[None, :]
                else:
                    v = np.zeros((N, N))
                    for x in range(2):
                        for y in range(2):
                            dq = np.linalg.norm(ends[y][None, :, :] - ends[x][:, None, :] + sh, axis=2)
                            with np.errstate(divide='ignore'): v += q[x][:, None]*q[y][None, :]/np.maximum(dq, 1e-30)
                J += np.where(farm, MU0/(4*np.pi)*v/E_CH, 0.0)
            for i, j in zip(*np.where((dd < near_a*a) & ~eye)):
                Pi, Pj = A.P[idx[i]], A.P[idx[j]] + sh
                rr = Pj[None, :, :] - Pi[:, None, :]; dsub = np.linalg.norm(rr, axis=2)
                E = MU0/(4*np.pi)*(m[i]@m[j] - 3*(rr@m[i])*(rr@m[j])/dsub**2)/dsub**3
                J[i, j] += np.sum(E*A.w[idx[i]][:, None]*A.w[idx[j]][None, :])/E_CH
    np.fill_diagonal(J, 0.0)
    return J*K_PER_EV, le/a, mom
if __name__ == "__main__":
    import sys, time
    from real_islands import RealArray
    from cand_response import STATES, names, NX, NY
    d = float(sys.argv[1]); A = RealArray(NX, NY, d)
    for label, kw in (("point far field, near 2.5a (old)", dict(far="point", near_a=2.5)), ("dumbbell far field, near 2.5a", dict(far="dumbbell", near_a=2.5)),
                      ("point far field, near 6a", dict(far="point", near_a=6.0)), ("dumbbell far field, near 6a", dict(far="dumbbell", near_a=6.0))):
        t0 = time.time(); J, le, mom = full_J2(A, **kw); e = {X: 0.5*STATES[X]@J@STATES[X]/A.L.N for X in names}; eC = e["C"]
        print(f"d={d} {label:34s}: E - E_C (K/island): " + ", ".join(f"{X} {e[X]-eC:+.2f}" for X in names if X != "C") + f"  [{time.time()-t0:.0f}s]", flush=True)
    is34 = A.is34; print("effective pole separation / edge-to-edge length: short", (le[is34]*472/ (472 - 172)).mean().round(3), " long l_e (nm)", (le[~is34]*472).mean().round(1), " mu =", (mom[~is34].mean()/mom[is34].mean()).round(3))
