"""N1: layered states of Chern, Morrison, Nisoli (PRL 111, 177201, Supplement) in the Cairo(d = 1/4) = Shakti language.
Chains = pairs of (i - j) lines with an Ising variable tau_n (X or X'); connectors Y, Y', w1, w3 follow from neighbours.
C = uniform tau, W = staggered tau.  Checks: all 2^6 sequences on a 12x12 torus are manifold states with the SAME z3
charge configuration; energies map onto a 1D Ising chain; sign of the nearest-neighbour coupling vs mu and island model."""
import numpy as np, itertools, json, sys
import needle; needle.GAP = 0.0; needle.SUBDIV = 8; needle.FIXED_M = True
from cairo_asi import CairoLattice
from hybrid_coupling import local_needle_coupling
from dimer_map import DimerMap
from stripes import X, Y, Xp, Yp, w1, w3
from mu_model import point_matrix, dumbbell_matrix, split_energy
def tau_state(tau, n):
    Lc = len(tau); assert n == 2*Lc; seq = []
    for m in range(Lc):
        a, b = tau[m], tau[(m + 1) % Lc]; seq.append(X if a > 0 else Xp)
        seq.append({(1, 1): Y, (-1, -1): Yp, (1, -1): w1, (-1, 1): w3}[(a, b)])
    s = np.empty(n*n*10)
    for i in range(n):
        for j in range(n): s[(i*n + j)*10:(i*n + j)*10 + 10] = seq[(i - j) % n]
    return s
if __name__ == "__main__":
  n = 12; d = float(sys.argv[1]) if len(sys.argv) > 1 else 0.25
  L = CairoLattice(n, n, d=d); D = DimerMap(L, local_needle_coupling(L)); z3 = L.vtype == 3
  taus = list(itertools.product([1, -1], repeat=6)); S = [tau_state(t, n) for t in taus]
  print("all 64 tau sequences are manifold states:", all(D.is_perfect(D.dimers(s)) for s in S))
  Q = np.array([L.charges(s) for s in S]); q0 = Q[0]
  print("z4 charges all zero:", bool(np.all(Q[:, ~z3] == 0)), "| z3 charges +-1:", bool(np.all(np.abs(Q[:, z3]) == 1)))
  print("z3 charge configuration identical for all 64 sequences:", bool(np.all(Q == q0)))
  # staggered (Neel) character: nearest z3 neighbours (partner pairs) and structure
  pos = L.vpos[z3]; qq = q0[z3]
  from scipy.spatial import cKDTree
  big = np.concatenate([pos + np.array([i, j])*L.box for i in (-1, 0, 1) for j in (-1, 0, 1)]); qb = np.tile(qq, 9)
  tr = cKDTree(big); dist, idx = tr.query(pos, k=6)
  for shell in range(1, 6): print(f"  z3 neighbour shell {shell}: distance {dist[:, shell].mean():.3f} (cell units), <q_i q_j> = {np.mean(qq*qb[idx[:, shell]]):+.2f}")
  out = {}
  mm = json.load(open("v2_mu.json")).get(f"{d:.4f}", {"fS": 0.585, "fL": 0.927})
  models = {"point": point_matrix(L), "needles f=0.95 (Chern et al.)": dumbbell_matrix(L, 0.95, 0.95), "realistic lengths": dumbbell_matrix(L, mm["fS"], mm["fL"])}
  A = np.array([[1] + [sum(t[m]*t[(m + r) % 6] for m in range(6)) for r in (1, 2, 3)] for t in taus], float)
  for name, (J, is34) in models.items():
      parts = np.array([split_energy(J, is34, s) for s in S])                      # (64, 3) per spin
      coef = [np.linalg.lstsq(A, parts[:, c]*L.N/n, rcond=None) for c in range(3)]   # per chain, per cell along the chain
      Jr = np.array([c[0] for c in coef]); res = max(float(np.abs(A@c[0] - parts[:, k]*L.N/n).max()) for k, c in enumerate(coef))
      out[name] = Jr.tolist()
      print(f"\n{name}: energy per cell along the chains, E/n = E0 + J1 sum_n tau_n tau_n+1 + J2 sum_n tau_n tau_n+2 + J3 ... (fit residual {res:.1e})")
      for r in (1, 2, 3):
          a_, b_, c_ = Jr[0][r], Jr[1][r], Jr[2][r]
          line = f"   J{r}(mu) = {a_:+.5f} {b_:+.5f} mu {c_:+.5f} mu^2 | mu=2: {a_+2*b_+4*c_:+.5f}, mu=3: {a_+3*b_+9*c_:+.5f}"
          if r == 1:
              roots = sorted(x.real for x in np.roots([c_, b_, a_]) if abs(x.imag) < 1e-12); line += f" | J1 = 0 at mu = {[round(x, 3) for x in roots]}"
          print(line)
  json.dump(out, open(f"n1_chern_d{d:.3f}.json", "w"), indent=1)
