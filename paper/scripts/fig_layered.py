import sys, os; from pathlib import Path; _H = Path(__file__).resolve().parent; _CODE = _H.parents[1] / "cairo_asi"
sys.path.insert(0, str(_H)); sys.path.insert(0, str(_CODE)); os.chdir(_CODE)   # data files are read relative to cairo_asi/
import numpy as np, json
from figstyle import *
from matplotlib.patches import Rectangle
UNIT = 1e-7*(790e3*((300 - 100)*100 + np.pi*50**2)*3e-27)**2/(472e-9)**3/1.380649e-23      # mu0 m_S^2/(4 pi a^3) in K
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.75), gridspec_kw=dict(width_ratios=[0.95, 1.1, 1.1]))
# (a) schematic: one Ising variable per chain
ax = axs[0]; rows = [("C", [1, 1, 1, 1, 1, 1], COL["C"]), ("W", [1, -1, 1, -1, 1, -1], COL["W"]), ("generic", [1, 1, -1, -1, -1, 1], "0.35")]
for r, (name, tau, c) in enumerate(rows):
    y = 2.2 - 1.1*r
    for n_, t in enumerate(tau):
        ax.add_patch(Rectangle((n_, y), 0.86, 0.62, fc=FILL["C"] if t > 0 else "#F3D9A4", ec=INK, lw=0.6))
        ax.text(n_ + 0.43, y + 0.31, "+" if t > 0 else "$-$", ha="center", va="center", fontsize=9)
        if n_ < 5 and tau[n_] != tau[n_ + 1]: ax.plot([n_ + 0.93, n_ + 0.93], [y - 0.1, y + 0.72], color=COL["L3p"], lw=1.6)
    ax.text(-0.25, y + 0.31, name, ha="right", va="center", fontsize=8, color=c, fontweight="bold")
ax.text(3.0, 3.25, "chain index $n$ ($\\tau_n=\\pm1$)", ha="center", fontsize=7.5); ax.annotate("", xy=(5.9, 3.05), xytext=(0.0, 3.05), arrowprops=dict(arrowstyle="->", lw=0.7, color=INK))
ax.plot([0.2, 0.2], [-0.72, -0.28], color=COL["L3p"], lw=1.6); ax.text(0.4, -0.5, "wall ($\\tau_n\\neq\\tau_{n+1}$)", fontsize=7, va="center")
ax.set_xlim(-1.9, 6.1); ax.set_ylim(-0.9, 3.5); ax.axis("off"); ax.set_title("(a) layered family", fontsize=8.5, loc="left", pad=4)
# (b) nearest-chain coupling vs mu for needles of reduced length f, Shakti point
ax = axs[1]; N6 = json.load(open("n6_needle_limit.json"))["0.25"]; mu = np.linspace(0.6, 3.6, 300); cm = plt.get_cmap("viridis")
for f, ls, lab_ in (("0.0", ":", "point dipoles"), ("0.6", "--", "$f=0.6$"), ("0.9", "-.", "$f=0.9$"), ("0.999", "-", "$f\\to1$ (needles)")):
    a_, b_, c_ = N6[f]; ax.plot(mu, a_ + b_*mu + c_*mu**2, ls, color=INK, lw=1.2, label=lab_)
ax.axhline(0, color="0.5", lw=0.6); ax.axvline(2.0, color=COL["L3p"], lw=0.8, ls=(0, (1, 1)))
ax.text(2.05, 0.107, "$\\mu=b/a$", fontsize=7, color=COL["L3p"], va="top")
ax.axhspan(-0.028, 0, color=FILL["C"], alpha=0.45, lw=0); ax.text(0.68, 0.106, "$J_1>0$:\nstaggered $\\tau$ (W)", fontsize=7, va="top"); ax.text(3.52, -0.014, "uniform $\\tau$ (C)", fontsize=7, va="center", ha="right")
ax.set_ylim(-0.028, 0.11); ax.set_xlim(0.6, 3.6); ax.set_xlabel("moment ratio $\\mu$"); ax.set_ylabel("$J_1$  ($\\mu_0m_S^2/4\\pi a^3$)")
ax.legend(loc="upper center", fontsize=6.5, frameon=False, ncol=2, bbox_to_anchor=(0.5, -0.24), columnspacing=1.0, handlelength=2.2)
ax.set_title("(b) chain coupling at $d=1/4$", fontsize=8.5, loc="left", pad=4)
# (c) realistic lengths: E_W - E_C per island, model curves and full realistic calculations
ax = axs[2]; M = json.load(open("v2_mu.json")); V = json.load(open("dmu_verify_v2.json")); R = json.load(open("v2_real.json")); mu = np.linspace(0.5, 4.6, 300)
mk = {"0.1700": "o", "0.2000": "s", "0.2500": "^"}; cc = {"0.1700": cm(0.15), "0.2000": cm(0.5), "0.2500": cm(0.82)}
for dk in ("0.1700", "0.2000", "0.2500"):
    a = np.array(M[dk]["needle"]["W"]) - np.array(M[dk]["needle"]["C"]); ax.plot(mu, (a[0] + a[1]*mu + a[2]*mu**2)*UNIT, color=cc[dk], lw=1.3, label=f"$d={float(dk):.2f}$")
    pts = []
    for v in V.values():
        if abs(v["d"] - float(dk)) > 1e-9: continue
        if {v["winner"], v["next"]} == {"W", "C"}: pts.append((v["mu"], -v["margin"] if v["winner"] == "W" else v["margin"]))
    pts.append((R[dk]["mu"], R[dk]["E"]["W"] - R[dk]["E"]["C"])); pts = np.array(sorted(set(pts)))
    ax.plot(pts[:, 0], pts[:, 1], mk[dk], ms=4.5, mfc="white", mec=cc[dk], mew=1.2, zorder=5)
ax.axhline(0, color="0.5", lw=0.6); ax.set_xlim(0.5, 4.6); ax.set_ylim(-4.2, 0.6); ax.set_xlabel("moment ratio $\\mu$"); ax.set_ylabel("$E_{\\rm W}-E_{\\rm C}$ (K per island)")
ax.plot([], [], "o", ms=4.5, mfc="white", mec="0.3", mew=1.2, label="full realistic islands")
ax.legend(loc="upper center", fontsize=6.5, frameon=False, ncol=2, bbox_to_anchor=(0.5, -0.24), columnspacing=1.0, handlelength=1.6)
ax.set_title("(c) realistic island lengths", fontsize=8.5, loc="left", pad=4)
plt.subplots_adjust(wspace=0.62, bottom=0.3); save(fig, "fig7_layered"); print("ok")
