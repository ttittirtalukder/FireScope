"""
Extra numbers and figures for the report, all computed from your own data
(results/features.csv + labels_frames.csv). Nothing is estimated or invented.

    python report_metrics.py

Outputs in results/
  confusion_full.png        confusion matrix of full FireScope: counts and row %
  binary_metrics.csv/.md    "alarm or not" view: precision, recall, F1, specificity
                            at two cut-offs (L2+ = needs action, L3+ = emergency)
  confidence_intervals.csv  95% intervals by resampling whole videos (bootstrap)
  time_to_alert.csv         per fire video: when you first labelled L2+/L3+ vs when
                            each version first reached it (seconds of video)
  far_by_group.png/.csv     false-alarm rate by video type: look-alikes (nf),
                            controlled flames (cf), real fires (other)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import evaluate_levels as ev
import firescope_core as fc

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FULL = "(c) FireScope (full)"


def load():
    feat = pd.read_csv(os.path.join(RES, "features.csv")).reset_index(drop=True)
    labels = pd.read_csv(os.path.join(HERE, "labels_frames.csv"))
    labels = labels[labels["level"] >= 0]
    feat = ev.add_versions(feat, hold_sec=0.5)
    data = ev.join_labels(feat, labels)
    versions = [c for c in feat.columns if c.startswith("(")]
    return feat, data, versions


def group_of(clip):
    if clip.startswith("nf"):
        return "Look-alikes (no flame)"
    if clip.startswith("cf"):
        return "Controlled flames"
    return "Real fires"


# ---------------------------------------------------------------- confusion
def confusion_figure(data):
    y, p = data["level"].values, data[FULL].values
    cm = np.zeros((5, 5), int)
    for a, b in zip(y, p):
        cm[a, b] += 1
    row = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.imshow(row, cmap="Oranges", vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{cm[i, j]}\n{row[i, j]:.0%}", ha="center", va="center", fontsize=8.5,
                    color="white" if row[i, j] > 0.6 else "black")
    ax.set_xticks(range(5), [f"L{k}" for k in range(5)])
    ax.set_yticks(range(5), [f"L{k} (n={cm[k].sum()})" for k in range(5)])
    ax.set_xlabel("FireScope level")
    ax.set_ylabel("Human label")
    ax.set_title("Full FireScope: count and share of each true level", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(RES, "confusion_full.png"), dpi=220)
    plt.close()
    return cm


# ---------------------------------------------------------------- binary
def binary(y, p, cut):
    t, q = y >= cut, p >= cut
    tp, fp, fn, tn = int((t & q).sum()), int((~t & q).sum()), int((t & ~q).sum()), int((~t & ~q).sum())
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "Precision": prec, "Recall": rec, "F1": f1, "Specificity": spec}


def binary_table(data, versions):
    rows = []
    for cut, name in [(2, "Needs action (L2+)"), (3, "Emergency (L3+)")]:
        for v in versions:
            rows.append({"Cut-off": name, "Version": v, **binary(data["level"].values, data[v].values, cut)})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "binary_metrics.csv"), index=False)
    with open(os.path.join(RES, "binary_metrics.md"), "w") as f:
        f.write("| Cut-off | Version | TP | FP | FN | TN | Precision | Recall | F1 | Specificity |\n")
        f.write("|---|---|---|---|---|---|---|---|---|---|\n")
        for _, r in df.iterrows():
            f.write(f"| {r['Cut-off']} | {r['Version']} | {r.TP} | {r.FP} | {r.FN} | {r.TN} | "
                    f"{r.Precision:.3f} | {r.Recall:.3f} | {r.F1:.3f} | {r.Specificity:.3f} |\n")
    return df


# ---------------------------------------------------------------- bootstrap
def bootstrap(data, versions, n=2000, seed=0):
    """Resample whole videos (frames of one video are not independent)."""
    rng = np.random.default_rng(seed)
    clips = data["clip"].unique()
    by_clip = {c: g for c, g in data.groupby("clip")}
    keys = ["Accuracy", "Mean level error (MAE)", "Missed emergencies (MER)", "False alarms (FAR)"]
    rows = []
    for v in versions:
        samples = {k: [] for k in keys}
        for _ in range(n):
            pick = rng.choice(clips, size=len(clips), replace=True)
            g = pd.concat([by_clip[c] for c in pick])
            m = ev.metrics(g["level"], g[v])
            for k in keys:
                samples[k].append(m[k])
        point = ev.metrics(data["level"], data[v])
        for k in keys:
            s = np.array(samples[k], float)
            s = s[~np.isnan(s)]
            rows.append({"Version": v, "Metric": k, "Value": point[k],
                         "95% low": np.percentile(s, 2.5) if len(s) else np.nan,
                         "95% high": np.percentile(s, 97.5) if len(s) else np.nan})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "confidence_intervals.csv"), index=False)
    return df


# ---------------------------------------------------------------- time to alert
def time_to_alert(feat, data, versions):
    rows = []
    for clip, lab in data.groupby("clip"):
        g = feat[feat["clip"] == clip].sort_values("t")
        for cut in (2, 3):
            hit = lab[lab["level"] >= cut]
            if hit.empty:
                continue
            t_true = float(hit["t_label"].min())
            row = {"clip": clip, "cut-off": f"L{cut}+", "first human label (s)": round(t_true, 1)}
            for v in versions:
                reached = g[g[v] >= cut]
                row[f"{v} first (s)"] = round(float(reached["t"].min()), 1) if len(reached) else np.nan
                row[f"{v} delay (s)"] = round(row[f"{v} first (s)"] - t_true, 1) if len(reached) else np.nan
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "time_to_alert.csv"), index=False)
    return df


# ---------------------------------------------------------------- FAR by group
def far_by_group(data, versions):
    d = data[data["level"] <= 1].copy()
    d["group"] = d["clip"].map(group_of)
    rows = []
    for grp, g in d.groupby("group"):
        for v in versions:
            rows.append({"group": grp, "version": v, "normal frames": len(g),
                         "false alarms": int((g[v] >= 2).sum()), "FAR": float((g[v] >= 2).mean())})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "far_by_group.csv"), index=False)

    groups = list(dict.fromkeys(df["group"]))
    x = np.arange(len(groups))
    w = 0.8 / len(versions)
    plt.figure(figsize=(7, 3.4))
    for k, v in enumerate(versions):
        vals = [df[(df.group == g) & (df.version == v)]["FAR"].values[0] for g in groups]
        plt.bar(x + (k - (len(versions) - 1) / 2) * w, vals, w, label=v)
    ns = [int(df[df.group == g]["normal frames"].iloc[0]) for g in groups]
    plt.xticks(x, [f"{g}\n(n={n})" for g, n in zip(groups, ns)])
    plt.ylabel("False-alarm rate")
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(RES, "far_by_group.png"), dpi=220)
    plt.close()
    return df


def main():
    feat, data, versions = load()
    versions = [v for v in versions if not v.startswith("(d)")]   # GBM needs --gbm; keep a-c here
    print(f"{len(data)} labelled frames from {data['clip'].nunique()} videos\n")

    cm = confusion_figure(data)
    print("Confusion matrix, full FireScope (rows = your label, columns = FireScope):")
    print(pd.DataFrame(cm, index=[f"L{k}" for k in range(5)], columns=[f"L{k}" for k in range(5)]).to_string(), "\n")

    b = binary_table(data, versions)
    print(b[["Cut-off", "Version", "Precision", "Recall", "F1", "Specificity"]].round(3).to_string(index=False), "\n")

    ci = bootstrap(data, versions)
    print("95% intervals (resampling whole videos):")
    for _, r in ci.iterrows():
        print(f"  {r.Version:32s} {r.Metric:26s} {r.Value:.3f}  [{r['95% low']:.3f}, {r['95% high']:.3f}]")

    t = time_to_alert(feat, data, versions)
    if len(t):
        cols = ["clip", "cut-off", "first human label (s)"] + [c for c in t.columns if "delay" in c]
        print("\nTime to alert (negative = earlier than your first label; labels are 2 s apart):")
        print(t[cols].to_string(index=False))

    g = far_by_group(data, versions)
    print("\nFalse alarms by video type:")
    print(g.round(3).to_string(index=False))
    print(f"\nSaved confusion_full.png, binary_metrics.csv/.md, confidence_intervals.csv, "
          f"time_to_alert.csv, far_by_group.png/.csv in {RES}")


if __name__ == "__main__":
    main()
