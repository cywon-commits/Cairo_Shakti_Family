import sys, os; from pathlib import Path; _H = Path(__file__).resolve().parent; _CODE = _H.parents[1] / "cairo_asi"
sys.path.insert(0, str(_H)); sys.path.insert(0, str(_CODE)); os.chdir(_CODE)   # data files are read relative to cairo_asi/
import numpy as np, json
from figstyle import *
from matplotlib.colors import ListedColormap
from scipy import ndimage
LAB = {"A": "A", "C": "C", "M": "M", "W": "W", "L3p": "L3$'$"}
def regions(ax, dg, kg, Wn, names, relabel=None, minfrac=0.012, fs=8, manual=None):
    """letter labels at the centre of each sufficiently large connected region (non-colour cue)"""
    for q, X in enumerate(names):
        lab, nlab = ndimage.label(Wn == q)
        for r in range(1, nlab + 1):
            m = lab == r
            if m.mean() < minfrac: continue
            dist = ndimage.distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1]; iy, ix = np.unravel_index(np.argmax(dist), dist.shape)
            if manual and X in manual:
                if manual[X] is None: continue
                ax.text(*manual[X], (relabel or LAB).get(X, LAB[X]), ha="center", va="center", fontsize=fs, fontweight="bold", color=INK); manual = {**manual, X: None}; continue
            ax.text(dg[ix], kg[iy], (relabel or LAB).get(X, LAB[X]), ha="center", va="center", fontsize=fs, fontweight="bold", color=INK)
def panel(ax, R, names, key, kmax, conv, dlim, relabel=None, manual=None):
    D = np.array(sorted(R)); dg = np.linspace(dlim[0], dlim[1], 280); kg = np.linspace(0, kmax, 220)
    E0 = {X: np.interp(dg, D, [R[d][X]["E0"] for d in D]) for X in names}; Q = {X: np.interp(dg, D, [R[d][X]["Q_" + key] for d in D]) for X in names}
    Wn = np.array([np.argmin([E0[X] - Q[X]*k for X in names], axis=0) for k in kg])
    ax.pcolormesh(dg, kg*conv, Wn, cmap=ListedColormap([FILL[X] for X in names]), vmin=-0.5, vmax=len(names) - 0.5, shading="auto", rasterized=True)
    regions(ax, dg, kg*conv, Wn, names, relabel, manual=manual); ax.set_xlim(*dlim); ax.set_ylim(0, kmax*conv); ax.set_xlabel("$d$")
spec = [("eps", "anisotropy $\\varepsilon$"), ("theta", "twist $\\theta$ (deg)"), ("eta", "axial strain $\\eta$ (%)")]
fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.7))
# ---- top: ideal needles (W = C degenerate at theta = 0) ----
R = {float(k): v for k, v in json.load(open("ideal_v2_resp.json")).items()}; V = json.load(open("ideal_v2_verify.json")); names = ["A", "C", "M", "L3p"]
for i, ((key, lab), kmax, conv) in enumerate(zip(spec, (0.012, np.radians(2.5), 0.012), (1, np.degrees(1), 100))):
    MAN = {"eps": {"L3p": None}, "theta": {"L3p": None}, "eta": {"C": (0.226, 0.58), "L3p": None, "A": None}}[key]
    ax = axs[0, i]; panel(ax, R, names, key, kmax, conv, (0.137, 0.25), relabel=None if key == "theta" else {"C": "C=W"}, manual=MAN)
    if key == "theta": ax.annotate("L3$'$", xy=(0.1525, 0.25), xytext=(0.178, 0.28), fontsize=8, fontweight="bold", color=INK, va="center", arrowprops=dict(arrowstyle="-", lw=0.7, color=INK))
    if key == "eta":
        ax.annotate("L3$'$", xy=(0.157, 0.3), xytext=(0.180, 0.52), fontsize=8, fontweight="bold", color=INK, va="center", arrowprops=dict(arrowstyle="-", lw=0.7, color=INK))
        ax.annotate("A", xy=(0.142, 0.07), xytext=(0.175, 0.07), fontsize=8, fontweight="bold", color=INK, va="center", arrowprops=dict(arrowstyle="-", lw=0.7, color=INK))
    for kk, v in V.items():
        d, knob, k = kk.split("_")
        if knob != key: continue
        w = "C" if v["winner"] == "W" else v["winner"]; ax.plot(float(d), float(k)*conv, "o", ms=3.6, mfc=COL[w], mec="k", mew=0.5, clip_on=False, zorder=4)
    ax.set_ylabel(lab); ax.set_title(f"({'abc'[i]}) ideal: {lab.split(' $')[0].split(' (')[0]}", fontsize=8.5, loc="left", pad=4)
# ---- bottom: realistic islands ----
R = {float(k): v for k, v in json.load(open("real_resp_v2.json")).items()}; T = json.load(open("real_verify_v2.json")); names = ["A", "C", "M", "W", "L3p"]
for i, ((key, lab), kmax, conv) in enumerate(zip(spec, (0.02, np.radians(1.5), 0.08), (1, np.degrees(1), 100))):
    ax = axs[1, i]; panel(ax, R, names, key, kmax, conv, (0.105, 0.25))
    for kk, v in T.items():
        dk, X, knob = kk.split("_")
        if knob == key and v["ok"]: ax.plot(float(dk), v["kstar"]*conv, "*", ms=8.5, mfc="white", mec="k", mew=0.8, clip_on=False, zorder=5)
    ax.set_ylabel(lab); ax.set_title(f"({'def'[i]}) realistic: {lab.split(' $')[0].split(' (')[0]}", fontsize=8.5, loc="left", pad=4)
hs = [plt.Line2D([], [], marker="o", ls="", mfc="0.6", mec="k", ms=4.5), plt.Line2D([], [], marker="*", ls="", mfc="white", mec="k", ms=9)]
fig.legend(hs, ["exact energies at finite deformation (colour = winner)", "predicted boundary, verified by direct calculation"], loc="lower center", ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 0.0))
plt.subplots_adjust(wspace=0.42, hspace=0.5, bottom=0.14); save(fig, "fig6_deform_phase"); print("ok")
