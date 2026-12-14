"""
Table V: how well FireScope rates severity, compared with simpler versions.

Needs
  results/features.csv   from:  python extract_features.py
  labels_frames.csv      from:  python label_frames.py

    python evaluate_levels.py
    python evaluate_levels.py --gbm        # also a trained classifier, tested on clips it never saw

Versions compared (all use the same detector output and the same smoother,
so the differences come only from the severity logic):
  (a) Flame size only    level from flame area alone: <0.1% L0, <3% L1, <8% L2, <20% L3, else L4
  (b) FireScope, no persistence   full rules, persistence filter switched off
  (c) FireScope (full)   full rules with the 2 s persistence filter (what the demo runs)
  (d) FireScope + GBM    optional: cost-sensitive classifier, leave-one-clip-out

Outputs in results/
  table_v.csv, table_v.md        main table
  table_v_per_clip.csv           the same numbers for each video
  confusion_v.png                confusion matrices, one per version
  timeline_<clip>.png            your labels vs each version over time
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import firescope_core as fc

HERE = os.path.dirname(os.path.abspath(__file__))
TH = fc.TH


def flame_only_level(a):
    if a < TH["min_flame"]:
        return 0
    if a < TH["small_flame"]:
        return 1
    if a < TH["spread_flame"]:
        return 2
    if a < TH["room_flame"]:
        return 3
    return 4


def no_persist_level(row):
    f = dict(row)
    f["fire_persist"] = 1.0
    return fc.rule_severity(f)


def smooth(levels, hold):
    sm = fc.Smoother(hold=hold)
    return np.array([sm.update(int(l)) for l in levels])


def add_versions(feat, hold_sec, gbm_preds=None):
    """Per clip, in time order: raw level of each version, then the smoother."""
    out = []
    for clip, g in feat.groupby("clip", sort=False):
        g = g.sort_values("t").copy()
        dt = float(np.median(np.diff(g["t"]))) if len(g) > 1 else 1.0
        hold = max(1, int(round(hold_sec / max(dt, 1e-6))))
        rec = g.to_dict("records")
        g["(a) Flame size only"] = smooth([flame_only_level(r["flame_area"]) for r in rec], hold)
        g["(b) FireScope, no persistence"] = smooth([no_persist_level(r) for r in rec], hold)
        g["(c) FireScope (full)"] = smooth([fc.rule_severity(r) for r in rec], hold)
        if gbm_preds is not None and clip in gbm_preds:
            g["(d) FireScope + GBM"] = smooth(gbm_preds[clip].loc[g.index].values, hold)
        out.append(g)
    return pd.concat(out)


def join_labels(feat, labels):
    """Each label gets the processed frame nearest in time (same clip)."""
    rows = []
    for clip, lab in labels.groupby("clip"):
        g = feat[feat["clip"] == clip].sort_values("t")
        if g.empty:
            print(f"  ! {clip}: labelled but not in features.csv (run extract_features.py)")
            continue
        ts = g["t"].values
        dt = float(np.median(np.diff(ts))) if len(ts) > 1 else 1.0
        for _, r in lab.iterrows():
            j = int(np.argmin(np.abs(ts - r["t"])))
            if abs(ts[j] - r["t"]) <= max(1.0, 2 * dt):
                row = g.iloc[j].to_dict()
                row["level"], row["t_label"] = int(r["level"]), r["t"]
                rows.append(row)
    return pd.DataFrame(rows)


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    r = fc.evaluate(y, p)
    emerg, normal = y >= 3, y <= 1
    return {
        "Accuracy": r["accuracy"],
        "Within 1 level": float(np.mean(np.abs(y - p) <= 1)),
        "Mean level error (MAE)": r["mean_abs_level_error"],
        "Missed emergencies (MER)": r["missed_emergency_rate"],
        "False alarms (FAR)": r["false_alarm_rate"],
        "Under-rated (pred < true)": float(np.mean(p < y)),
        "Frames": int(len(y)),
        "L3-L4 frames": int(emerg.sum()),
        "L0-L1 frames": int(normal.sum()),
        "_confusion": r["confusion"],
    }


def gbm_leave_one_clip_out(feat, data):
    """Train on the labelled frames of all other clips, predict every frame of the held-out clip."""
    preds = {}
    for clip in data["clip"].unique():
        train = data[data["clip"] != clip]
        if train["level"].nunique() < 2:
            continue
        clf = fc.train_severity(train, features=fc.ALL_FEATURES)
        g = feat[feat["clip"] == clip]
        preds[clip] = pd.Series(clf.predict(g[fc.ALL_FEATURES].values), index=g.index)
    return preds


def to_markdown(table):
    cols = list(table.columns)
    lines = ["| Version | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for name, r in table.iterrows():
        cells = [f"{v:.0f}" if c in ("Frames", "L3-L4 frames", "L0-L1 frames") else
                 ("n/a" if pd.isna(v) else f"{v:.3f}") for c, v in r.items()]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=os.path.join(HERE, "results", "features.csv"))
    ap.add_argument("--labels", default=os.path.join(HERE, "labels_frames.csv"))
    ap.add_argument("--hold-sec", type=float, default=0.5,
                    help="smoother hold in seconds (the demo holds 15 frames = 0.5 s at 30 fps)")
    ap.add_argument("--gbm", action="store_true", help="add (d): classifier, leave-one-clip-out")
    args = ap.parse_args()
    res = os.path.join(HERE, "results")
    os.makedirs(res, exist_ok=True)

    feat = pd.read_csv(args.features)
    missing = [c for c in fc.ALL_FEATURES + ["clip", "t"] if c not in feat.columns]
    if missing:
        raise SystemExit(f"features.csv lacks {missing}. Delete it and rerun: python extract_features.py")
    labels = pd.read_csv(args.labels)
    labels = labels[labels["level"] >= 0]                     # drop "unsure"
    print(f"{len(labels)} labels from {labels['clip'].nunique()} clips; "
          f"features: {len(feat)} frames from {feat['clip'].nunique()} clips")

    gbm_preds = None
    if args.gbm:
        base = join_labels(feat.reset_index(drop=True), labels)
        if base["clip"].nunique() < 3:
            print("  ! --gbm needs labels from at least 3 clips; skipping (d)")
        else:
            feat = feat.reset_index(drop=True)
            gbm_preds = gbm_leave_one_clip_out(feat, base)

    feat = add_versions(feat.reset_index(drop=True), args.hold_sec, gbm_preds)
    data = join_labels(feat, labels)
    versions = [c for c in feat.columns if c.startswith("(")]
    print("Label counts:", data["level"].value_counts().sort_index().to_dict())

    results = {v: metrics(data["level"], data[v]) for v in versions}
    table = pd.DataFrame({v: {k: x for k, x in r.items() if not k.startswith("_")}
                          for v, r in results.items()}).T
    table.to_csv(os.path.join(res, "table_v.csv"))
    with open(os.path.join(res, "table_v.md"), "w") as f:
        f.write(to_markdown(table) + "\n")
    print("\n" + table.round(3).to_string())

    per_clip = []
    for clip, g in data.groupby("clip"):
        for v in versions:
            m = {k: x for k, x in metrics(g["level"], g[v]).items() if not k.startswith("_")}
            per_clip.append({"clip": clip, "version": v, **m})
    pd.DataFrame(per_clip).to_csv(os.path.join(res, "table_v_per_clip.csv"), index=False)

    # Confusion matrices
    fig, axes = plt.subplots(1, len(versions), figsize=(4.2 * len(versions), 4.2))
    axes = np.atleast_1d(axes)
    for ax, v in zip(axes, versions):
        cm = results[v]["_confusion"]
        ax.imshow(cm, cmap="Oranges")
        for i in range(5):
            for j in range(5):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() * 0.6 else "black", fontsize=9)
        ax.set_xticks(range(5), [f"L{k}" for k in range(5)])
        ax.set_yticks(range(5), [f"L{k}" for k in range(5)])
        ax.set_xlabel("Predicted")
        ax.set_title(v, fontsize=10)
    axes[0].set_ylabel("Your label")
    plt.tight_layout()
    plt.savefig(os.path.join(res, "confusion_v.png"), dpi=200)
    plt.close()

    # Timelines
    styles = {"(a)": ":", "(b)": "--", "(c)": "-", "(d)": "-."}
    for clip, g in feat.groupby("clip"):
        lab = data[data["clip"] == clip]
        if lab.empty:
            continue
        plt.figure(figsize=(8, 3))
        plt.scatter(lab["t_label"], lab["level"], s=22, color="black", zorder=5, label="Your label")
        for k, v in enumerate(versions):     # small offsets so overlapping lines stay visible
            off = (k - (len(versions) - 1) / 2) * 0.07
            plt.step(g["t"], g[v] + off, where="post", ls=styles[v[:3]], lw=1.6, label=v)
        plt.yticks(range(5), [f"L{k}" for k in range(5)])
        plt.xlabel("Video time (s)")
        plt.title(clip, fontsize=10)
        plt.legend(fontsize=7, loc="upper left")
        plt.tight_layout()
        safe = os.path.splitext(clip)[0][:40]
        plt.savefig(os.path.join(res, f"timeline_{safe}.png"), dpi=200)
        plt.close()

    print(f"\nSaved table_v.csv, table_v.md, table_v_per_clip.csv, confusion_v.png and timeline_*.png in {res}")
    small = table["L3-L4 frames"].iloc[0] < 30 or table["L0-L1 frames"].iloc[0] < 30
    if small:
        print("Note: fewer than 30 frames in L3-L4 or L0-L1, so MER/FAR rest on few frames. "
              "Say so in the report, or label more frames from those situations.")


if __name__ == "__main__":
    main()
