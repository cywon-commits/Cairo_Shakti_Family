import sys, os; from pathlib import Path; _H = Path(__file__).resolve().parent; _CODE = _H.parents[1] / "cairo_asi"
sys.path.insert(0, str(_H)); sys.path.insert(0, str(_CODE)); os.chdir(_CODE)   # data files are read relative to cairo_asi/
import numpy as np, json
from figstyle import *
from matplotlib.colors import ListedColormap
M = json.load(open("v2_mu.json")); R = json.load(open("v2_real.json")); V = json.load(open("dmu_verify_v2.json")); N3 = json.load(open("n3_search.json"))
D = np.array(sorted(float(k) for k in M)); keys = list(M[f"{D[0]:.4f}"]["needle"])
S = {k: np.array([M[f"{d:.4f}"]["needle"][k] for d in D]) for k in keys}                      # (nd, 3)
dg = np.linspace(D[0], D[-1], 300); mg = np.linspace(0.4, 5.6, 320)
Sg = {k: np.array([np.interp(dg, D, S[k][:, c]) for c in range(3)]) for k in keys}            # (3, ng)
cls = {"A": 0, "W": 1, "C": 1, "X0": 1, "L3p": 2}                                             # C and W: one (layered) family
E = np.array([[Sg[k][0] + mu*Sg[k][1] + mu*mu*Sg[k][2] for k in keys] for mu in mg])          # (nm, nk, ng)
win = np.argmin(E, axis=1); Wn = np.vectorize(lambda q: cls.get(keys[q], 3))(win)
print("other candidates winning anywhere:", sorted({keys[q] for q in np.unique(win) if keys[q] not in cls}))
fig, ax = plt.subplots(figsize=(3.4, 3.15))
ax.pcolormesh(dg, mg, Wn, cmap=ListedColormap([FILL["A"], FILL["W"], FILL["L3p"], "0.8"]), vmin=-0.5, vmax=3.5, shading="auto", rasterized=True)
a = Sg["W"] - Sg["C"]; mu0 = -a[1]/(2*a[2]); ok = (mu0 > 0.4) & (Wn[np.clip(np.searchsorted(mg, mu0), 0, len(mg) - 1), np.arange(len(dg))] == 1)
ax.plot(dg[ok], mu0[ok], color=COL["C"], lw=1.2, ls=(0, (4, 2)))
ax.plot(D, [R[f"{d:.4f}"]["mu"] for d in D], "k-", lw=1.5)
for v in V.values():
    w = v["winner"]; deg = {v["winner"], v["next"]} == {"W", "C"} and v["margin"] < 0.15
    ax.plot(v["d"], v["mu"], "o", ms=4.2, mfc="white" if deg else COL["W" if w == "C" else w], mec="k", mew=0.6, zorder=5)
for name, r in N3.items():
    if r["model"] != "real" or name.endswith("_long"): continue
    ax.plot(r["d"], r["12x12"]["mu"], "*", ms=8.5, mfc="white", mec="k", mew=0.8, zorder=6, clip_on=False)
ax.text(0.133, 3.6, "A", fontsize=11, fontweight="bold", color=INK, ha="center"); ax.text(0.221, 1.15, "W", fontsize=11, fontweight="bold", color=INK, ha="center")
ax.annotate("L3$'$", xy=(0.1545, 0.72), xytext=(0.118, 0.75), fontsize=10, fontweight="bold", color=INK, va="center", arrowprops=dict(arrowstyle="-", lw=0.7, color=INK))
ax.text(0.237, 2.02, "W = C", fontsize=7, color=COL["C"], ha="center", va="bottom", rotation=11)
ax.set_xlim(D[0], D[-1]); ax.set_ylim(0.4, 5.6); ax.set_xlabel("$d$"); ax.set_ylabel("moment ratio $\\mu=m_{\\rm long}/m_{\\rm short}$")
hs = [plt.Line2D([], [], color="k", lw=1.5), plt.Line2D([], [], color=COL["C"], lw=1.2, ls=(0, (4, 2))), plt.Line2D([], [], marker="o", ls="", mfc="0.6", mec="k", ms=4.5), plt.Line2D([], [], marker="*", ls="", mfc="white", mec="k", ms=8.5)]
fig.legend(hs, ["equal-width islands (fixed gaps)", "layered family degenerate", "full realistic islands (colour = winner)", "unbiased searches"], loc="lower center", ncol=2, frameon=False, fontsize=6.3, bbox_to_anchor=(0.5, 0.0), columnspacing=0.8, handlelength=1.8)
plt.subplots_adjust(left=0.15, right=0.97, top=0.97, bottom=0.27); save(fig, "fig8_dmu"); print("ok")
