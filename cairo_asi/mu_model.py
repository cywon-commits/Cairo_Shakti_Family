"""Island-pair coupling matrices for unit moments, to be combined as E = S_SS + mu S_LS + mu^2 S_LL
(S = z3-z4 'short' islands, L = partner 'long' islands; units mu0 m_S^2 / (4 pi a^3), a = z3-z4 edge length).
point_matrix: point dipoles at island centres.  dumbbell_matrix: two charges +-1/l at the island ends (needle of
length l = frac * edge length), i.e. the exact field of a uniformly magnetised thin needle."""
import numpy as np
def _geom(L):
    is34 = np.array([L.vtype[L.edges[k]].sum() == 7 for k in range(L.N)]); a = L.elen[is34].mean()
    return is34, a, L.epos/a, L.edir, L.box/a, L.elen/a
def point_matrix(L, rc=40.0):
    is34, a, C, m, box, _ = _geom(L); N = L.N; J = np.zeros((N, N)); mm = m@m.T
    nx, ny = int(np.ceil(rc/box[0])) + 1, int(np.ceil(rc/box[1])) + 1
    for sx in range(-nx, nx + 1):
        for sy in range(-ny, ny + 1):
            r = C[None, :, :] - C[:, None, :] + np.array([sx, sy])*box; d = np.linalg.norm(r, axis=2); ok = (d > 1e-9) & (d < rc)
            with np.errstate(divide="ignore", invalid="ignore"):
                v = (mm - 3*np.einsum('id,ijd->ij', m, r)*np.einsum('jd,ijd->ij', m, r)/d**2)/d**3
            J += np.where(ok, v, 0.0)
    return J, is34
def dumbbell_matrix(L, frac_S=1.0, frac_L=1.0, rc=40.0):
    is34, a, C, m, box, el = _geom(L); N = L.N; J = np.zeros((N, N))
    ell = el*np.where(is34, frac_S, frac_L); ends = [C + 0.5*ell[:, None]*m, C - 0.5*ell[:, None]*m]; q = [1/ell, -1/ell]
    nx, ny = int(np.ceil(rc/box[0])) + 1, int(np.ceil(rc/box[1])) + 1
    for sx in range(-nx, nx + 1):
        for sy in range(-ny, ny + 1):
            sh = np.array([sx, sy])*box; dc = np.linalg.norm(C[None, :, :] - C[:, None, :] + sh, axis=2); ok = (dc > 1e-9) & (dc < rc)
            v = np.zeros((N, N))
            for a_ in range(2):
                for b_ in range(2):
                    d = np.linalg.norm(ends[b_][None, :, :] - ends[a_][:, None, :] + sh, axis=2)
                    with np.errstate(divide="ignore"): v += q[a_][:, None]*q[b_][None, :]/np.maximum(d, 1e-12)
            J += np.where(ok, v, 0.0)
    return J, is34
def split_energy(J, is34, s):
    """per-spin (SS, LS, LL) parts of E = (1/2N) s J s"""
    S = is34*s; G = (~is34)*s; N = len(s)
    return np.array([0.5*S@J@S, S@J@G, 0.5*G@J@G])/N
