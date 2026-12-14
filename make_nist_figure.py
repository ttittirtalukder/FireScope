"""
Figure: NIST kitchen fire, FireScope alerts in fire-time (minutes on the NIST test clock),
with and without the persistence filter, against the official NIST event times.

    python make_nist_figure.py        -> results/nist_firetime.png
Edit the numbers below if you rerun the video.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NIST = {"Smoke alarm": 12.63, "Pan ignition": 17.52, "Flashover": 26.87, "Peak heat release": 34.28}
RUNS = {
    "Without persistence": [(19.48, "L1")],
    "With persistence\n(full FireScope)": [(30.48, "L3"), (32.23, "L4")],
}
COL = {"L1": "#E8B400", "L2": "#F08A00", "L3": "#E0531F", "L4": "#B3171B"}

fig, ax = plt.subplots(figsize=(8, 3.0))
for name, t in NIST.items():
    ax.axvline(t, color="#555", lw=1, ls="--", zorder=1)
    ax.text(t, 2.55, f"{name}\n{t:.1f} min", ha="center", va="bottom", fontsize=8, color="#333",
            bbox=dict(fc="white", ec="none", pad=1.5), zorder=2)
for y, (run, alerts) in zip([1.6, 0.6], RUNS.items()):
    ax.hlines(y, 10, 36, color="#ddd", lw=8, zorder=0)
    for t, lv in alerts:
        ax.scatter(t, y, s=170, color=COL[lv], zorder=3, edgecolor="white", lw=1.2)
        ax.text(t, y + 0.28, f"{lv}\n{t:.1f}", ha="center", va="bottom", fontsize=8,
                bbox=dict(fc="white", ec="none", pad=1), zorder=4)
    ax.text(9.6, y, run, ha="right", va="center", fontsize=9)
ax.set_xlim(10, 36); ax.set_ylim(0.1, 3.3)
ax.set_yticks([]); ax.set_xlabel("NIST test time (min)")
for s in ("left", "right", "top"):
    ax.spines[s].set_visible(False)
fig.text(0.99, 0.0, "Timelapse: 1 s of video ≈ 7–9 min of fire, so the 2 s persistence window ≈ 15 min of fire",
        ha="right", va="bottom", fontsize=7, color="#666", style="italic")
plt.subplots_adjust(bottom=0.25)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "nist_firetime.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
plt.savefig(out, dpi=220, bbox_inches="tight")
print("Saved", out)
