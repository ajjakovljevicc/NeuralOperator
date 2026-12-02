import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COLORS = {"sbno": "#2a78d6", "plugin": "#eb6834", "sinkhorn": "#4aaf1b", "emd": "#eda100"}
LABELS = {"sbno": "Neural operator (ours)", "plugin": "Gaussian plug-in",
          "sinkhorn": "Sinkhorn entropic map", "emd": "Exact EMD + 1-NN"}
MARKERS = {"sbno": "o", "plugin": "s", "sinkhorn": "D", "emd": "^"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID, "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "legend.frameon": False,
})


def style(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


res = json.load(open("results.json"))

#accuracy dot plot (log x: values span 0.04 to 1.5)
acc = res["accuracy"]
fams = list(acc)[::-1]
fig, ax = plt.subplots(figsize=(8.2, 4.3))
style(ax)
dodge = {"sbno": 0.24, "plugin": 0.08, "sinkhorn": -0.08, "emd": -0.24}   # keep ties visible
for meth in ("emd", "sinkhorn", "plugin", "sbno"):
    xs = [acc[f][meth]["mean"] for f in fams]
    ax.scatter(xs, [i + dodge[meth] for i in range(len(fams))], s=60, color=COLORS[meth],
               marker=MARKERS[meth], edgecolor=SURFACE, linewidth=1.2, zorder=3, label=LABELS[meth])
for i, f in enumerate(fams):
    for meth in ("sbno", "plugin"):
        v = acc[f][meth]["mean"]
        ax.annotate(f"{v:.3f}", (v, i + dodge[meth]), xytext=(-8, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=8, color=INK if meth == "sbno" else INK2)
ax.set_ylim(-0.6, len(fams) - 0.4)
ax.set_xscale("log")
ax.set_xlim(left=0.02)
ax.set_yticks(range(len(fams)), fams)
ax.set_xlabel("Map error vs exact Brenier map  (NMSE, log scale, lower is better)")
ax.set_title(f"Out-of-sample map error, d = {res['d']}, n = m = {res['n']} samples",
             loc="left", fontsize=11, color=INK)
handles, labels = ax.get_legend_handles_labels()
order = [labels.index(LABELS[k]) for k in ("sbno", "plugin", "sinkhorn", "emd")]
ax.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper center",
          bbox_to_anchor=(0.42, -0.2), ncol=4, fontsize=8.5, handletextpad=0.3, columnspacing=1.2)
fig.tight_layout()
fig.savefig("fig_accuracy.png", dpi=160)

#2. small multiples: error vs n | time vs n
sw, tm = res["sample_sweep"], res["timing_seconds"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.7))
for ax in (a1, a2):
    style(ax)
ns = sorted(int(k) for k in sw)
for meth in ("sinkhorn", "plugin", "sbno"):
    a1.plot(ns, [sw[str(n)][meth] for n in ns], color=COLORS[meth], marker=MARKERS[meth],
            lw=2, ms=7, mec=SURFACE, mew=1.2, label=LABELS[meth])
a1.set_xscale("log", base=2)
a1.set_xticks(ns, [str(n) for n in ns])
a1.set_ylim(bottom=0)
a1.set_xlabel("samples per measure (n = m)")
a1.set_ylabel("NMSE vs exact map")
a1.set_title("Error vs sample size (trained on n ≤ 512)", loc="left", fontsize=11, color=INK)
a1.legend(fontsize=8.5)
nt = sorted(int(k) for k in tm)
for meth in ("emd", "sinkhorn", "plugin", "sbno"):
    a2.plot(nt, [tm[str(n)][meth] * 1e3 for n in nt], color=COLORS[meth], marker=MARKERS[meth],
            lw=2, ms=7, mec=SURFACE, mew=1.2, label=LABELS[meth])
a2.set_xscale("log", base=2)
a2.set_yscale("log")
a2.set_xticks(nt, [str(n) for n in nt])
a2.set_xlabel("samples per measure (n = m)")
a2.set_ylabel("wall time per problem (ms, log)")
a2.set_title("Time to an out-of-sample map (CPU, 2 threads)", loc="left", fontsize=11, color=INK)
a2.legend(fontsize=8.5)
fig.tight_layout()
fig.savefig("fig_scaling.png", dpi=160)
print("wrote fig_accuracy.png, fig_scaling.png")
