import sys, os; from pathlib import Path; _H = Path(__file__).resolve().parent; _CODE = _H.parents[1] / "cairo_asi"
sys.path.insert(0, str(_H)); sys.path.insert(0, str(_CODE)); os.chdir(_CODE)   # data files are read relative to cairo_asi/
import numpy as np, json, glob
from figstyle import *
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Polygon, Rectangle
from chessboard import chess_coords
import needle; needle.GAP = 0.0; needle.SUBDIV = 8; needle.FIXED_M = True
from cairo_asi import CairoLattice
from hybrid_coupling import local_needle_coupling
from dimer_map import DimerMap
from plot_phases import tile
from cand_response import CairoLattice4
exec(open(_H / "fig_lattice.py").read().split("# ---------- Fig. 2")[0].split("# ---------- helpers for state drawings ----------")[1])
# ======================= Fig. 4: shapes of M and L3' =======================
from cairo2 import S0
from selection_T import FastDimers
L4 = CairoLattice(4, 2, d=0.20); F = FastDimers(L4, local_needle_coupling(L4)); ps = np.array([F.psi(x) for x in S0])
M4 = S0[np.flatnonzero((np.abs(np.abs(ps[:, 0]) - 1) < 1e-9) & (np.abs(np.abs(ps[:, 1]) - 1) < 1e-9))[0]]
LM = CairoLattice(8, 8, d=0.153); DM = DimerMap(LM, local_needle_coupling(LM)); sM = tile(M4, 4, 2, 8)
LL = CairoLattice(12, 12, d=0.153); DL = DimerMap(LL, local_needle_coupling(LL)); sL = np.load("L3alt_d0.153_n12.npy")
R = {float(k): v for k, v in json.load(open("ideal_v2_resp.json")).items()}          # ideal needles, exact far field
D = np.array(sorted(R)); names = ["A", "C", "M", "L3p"]; lab = {"A": "A", "C": "C = W", "M": "M", "L3p": "L3$'$"}
fig = plt.figure(figsize=(7.0, 5.1)); gs = gridspec.GridSpec(2, 3, width_ratios=[1, 1, 1.05], wspace=0.48, hspace=0.42)
ax = fig.add_subplot(gs[0, 0]); draw_real(ax, LM, DM, sM); ax.set_title("(a) M in real space", fontsize=8.5, loc="left", pad=3)
ax = fig.add_subplot(gs[0, 1]); draw_real(ax, LL, DL, sL); ax.set_title("(b) L3$'$ in real space", fontsize=8.5, loc="left", pad=3)
ax = fig.add_subplot(gs[0, 2]); Emin = np.array([min(R[d][X]["E0"] for X in names) for d in D])
for X in names: ax.plot(D, (np.array([R[d][X]["E0"] for d in D]) - Emin)*1e3, "o-", ms=2.6, color=COL[X], label=lab[X], lw=1.1)
ax.set_ylim(-0.6, 16); ax.set_xlabel("$d$"); ax.set_ylabel("$E-E_{\\min}$ ($10^{-3}D/a^3$)", fontsize=8)
def cross(X, Y):
    f = np.array([R[d][X]["E0"] - R[d][Y]["E0"] for d in D]); i = np.flatnonzero(np.sign(f[:-1]) != np.sign(f[1:]))[0]
    return D[i] - f[i]*(D[i + 1] - D[i])/(f[i + 1] - f[i])
w0, w1 = cross("A", "L3p"), cross("L3p", "C"); print(f"L3' window (linear interpolation between grid points): {w0:.4f} - {w1:.4f}")
ax.axvspan(w0, w1, color=FILL["L3p"], alpha=0.5, lw=0)
ax.legend(loc="upper right", fontsize=6.0, frameon=True, framealpha=0.95); ax.set_title("(c) zero-field energies", fontsize=8.5, loc="left", pad=3)
ins = ax.inset_axes([0.50, 0.13, 0.47, 0.36])
for X in names: ins.plot(D, (np.array([R[d][X]["E0"] for d in D]) - Emin)*1e3, "o-", ms=2.2, color=COL[X], lw=1.0)
ins.axvspan(w0, w1, color=FILL["L3p"], alpha=0.5, lw=0); ins.set_xlim(0.1435, 0.1585); ins.set_ylim(-0.3, 5.5); ins.tick_params(labelsize=5.5, length=2, pad=1)
ins.set_xticks([0.145, 0.155]); ins.set_yticks([0, 2, 4])
ax = fig.add_subplot(gs[1, 0]); draw_chess(ax, LM, DM, sM, win=5); ax.set_title("(d) M on the chessboard", fontsize=8.5, loc="left", pad=3)
ax = fig.add_subplot(gs[1, 1]); draw_chess(ax, LL, DL, sL, win=5); ax.set_title("(e) L3$'$ on the chessboard", fontsize=8.5, loc="left", pad=3)
ax = fig.add_subplot(gs[1, 2]); y = np.arange(0, 12)
hM = np.full(12, 0.5); hL = np.array([0.5 if (k // 3) % 2 == 0 else 2.5 for k in range(12)])
ax.step(y, hM + 0.06, where="mid", color=COL["M"], lw=1.6, label="M: uniform $\\bar h=\\frac{1}{2}$")
ax.step(y, hL, where="mid", color=COL["L3p"], lw=1.6, label="L3$'$: layers at $\\frac{1}{2}$ and $\\frac{5}{2}$")
pass
ax.annotate("", xy=(8.1, 2.45), xytext=(8.1, 0.62), arrowprops=dict(arrowstyle="<->", lw=0.8, color="0.35"))
ax.text(7.95, 1.5, "$\\Delta\\bar h=2$", fontsize=6, color="0.35", va="center", ha="right")
ax.set_yticks([0, 0.5, 1, 1.5, 2, 2.5, 3]); ax.set_yticklabels(["0", "", "1", "", "2", "", "3"]); ax.set_ylim(-0.25, 3.3)
ax.set_xlabel("chessboard row"); ax.set_ylabel("local mean height $\\bar h$")
ax.text(0.2, -0.12, "M: uniform, $\\bar h=\\frac{1}{2}$", fontsize=6.8, color=COL["M"], va="bottom")
ax.text(0.2, 2.62, "L3$'$", fontsize=6.8, color=COL["L3p"], va="bottom")
ax.set_title("(f) local height (schematic)", fontsize=8.5, loc="left", pad=3)
save(fig, "fig4_ladder")
# ======================= Fig. 5: the three deformations =======================
def draw_lat(ax, L, color, lw, z=1, alpha=1.0, mk=True):
    for k, (u, v) in enumerate(L.edges):
        p = L.vpos[u]; q = p + L.mic(L.vpos[v] - p)
        ax.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=lw, solid_capstyle="round", zorder=z, alpha=alpha)
    if mk:
        for v, zt in enumerate(L.vtype): ax.plot(*L.vpos[v], "o", ms=4.2 if zt == 4 else 3.0, color=COL["A"] if zt == 4 else COL["C"], zorder=z + 1, alpha=alpha)
cases = [("(a) undeformed", {}, "$p4g$: rotation $R$\nand mirrors $\\sigma$"),
         ("(b) anisotropy\n$\\varepsilon=d_1-d_2$", {"eps": 0.08}, "breaks $R$\nA and M respond"),
         ("(c) twist $\\theta$\nof each partner pair", {"theta": np.radians(14)}, "breaks $\\sigma$\nC and M respond"),
         ("(d) axial strain $\\eta$", {"eta": 0.22}, "breaks $x\\leftrightarrow y$\nM and L3$'$ respond")]
fig, axs = plt.subplots(1, 4, figsize=(7.0, 2.9))
d0 = 0.16; ctr = np.array([1.5, 1.5])
for ax, (title, kw, note) in zip(axs, cases):
    L0 = CairoLattice4(3, 3, d0); L1 = CairoLattice4(3, 3, d0, **kw)
    if "eta" in kw:
        sc = np.array([1 + kw["eta"]/2, 1 - kw["eta"]/2]); L1.vpos = L1.vpos + ctr - ctr*sc       # strain about the window centre
    if kw:
        draw_lat(ax, L0, "0.80", 1.0, z=1, mk=False)
        if "eta" not in kw:
            for v in range(len(L0.vtype)):
                if L0.vtype[v] == 3:
                    p0, p1 = L0.vpos[v], L1.vpos[v]
                    if all(0.45 < q < 2.55 for q in (*p0, *p1)) and np.linalg.norm(p1 - p0) > 0.012:
                        ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="-|>", lw=0.8, color=COL["L3p"], mutation_scale=7), zorder=6)
        else:
            for a, b in (((1.5, 1.5), (2.55, 1.5)), ((1.5, 1.5), (0.45, 1.5))):
                ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", lw=1.8, color=COL["L3p"], mutation_scale=10), zorder=6)
            for a, b in (((1.5, 2.6), (1.5, 2.2)), ((1.5, 0.4), (1.5, 0.8))):
                ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", lw=1.8, color=COL["L3p"], mutation_scale=10), zorder=6)
    draw_lat(ax, L1, INK, 1.2, z=3)
    ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(0.35, 2.65); ax.set_ylim(0.35, 2.65)
    ax.set_title(title, fontsize=8.2, loc="left", pad=3); ax.text(0.5, -0.05, note, transform=ax.transAxes, ha="center", va="top", fontsize=7)
plt.subplots_adjust(wspace=0.16, bottom=0.2, top=0.82); save(fig, "fig5_deformations")
print("ok")
