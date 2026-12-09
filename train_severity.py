"""
Step 5: train the severity classifier and produce the results for the paper.

Needs results/features.csv (from extract_features.py) and labels.csv
(fill in labels_template.csv: one row per clip segment, level 0-4).

    python train_severity.py

Outputs in results/: results_table.csv, confusion.png, feature_importance.png,
and models/severity_gbm.joblib for the live demo.
"""
import argparse
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import GroupShuffleSplit

import firescope_core as fc

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=os.path.join(HERE, "results", "features.csv"))
    ap.add_argument("--labels", default=os.path.join(HERE, "labels.csv"))
    ap.add_argument("--test-size", type=float, default=0.3)
    ap.add_argument("--alpha", type=float, default=3.0, help="cost weight for high levels")
    args = ap.parse_args()
    res = os.path.join(HERE, "results")
    os.makedirs(res, exist_ok=True)
    os.makedirs(os.path.join(HERE, "models"), exist_ok=True)

    data = fc.attach_labels(pd.read_csv(args.features), pd.read_csv(args.labels))
    print(f"{len(data)} labelled frames from {data['clip'].nunique()} clips")
    print(data["level"].value_counts().sort_index().to_string())

    # Split by clip, not frame: frames of one clip are near-duplicates.
    gss = GroupShuffleSplit(n_splits=1, test_size=args.test_size, random_state=0)
    tr, te = next(gss.split(data, data["level"], groups=data["clip"]))
    train, test = data.iloc[tr], data.iloc[te]
    print("train clips:", sorted(train["clip"].unique()))
    print("test clips: ", sorted(test["clip"].unique()))

    results = {}
    results["A: detector only"] = fc.evaluate(test["level"], np.where(test["flame_area"] > 0, 3, 0))
    clf_frame = fc.train_severity(train, features=fc.FRAME_FEATURES, alpha=args.alpha)
    results["B: per-frame classifier"] = fc.evaluate(test["level"], clf_frame.predict(test[fc.FRAME_FEATURES].values))
    results["Rules"] = fc.evaluate(test["level"], test["rule_level"])
    clf = fc.train_severity(train, features=fc.ALL_FEATURES, alpha=args.alpha)
    results["FireScope (full)"] = fc.evaluate(test["level"], clf.predict(test[fc.ALL_FEATURES].values))
    no_ctx = [f for f in fc.ALL_FEATURES if f not in ("person", "stove_overlap", "unattended_sec")]
    clf_nc = fc.train_severity(train, features=no_ctx, alpha=args.alpha)
    results["Ablation: no context"] = fc.evaluate(test["level"], clf_nc.predict(test[no_ctx].values))

    cols = ["accuracy", "mean_abs_level_error", "missed_emergency_rate", "false_alarm_rate", "n_frames"]
    table = pd.DataFrame({k: {m: r[m] for m in cols} for k, r in results.items()}).T
    table.to_csv(os.path.join(res, "results_table.csv"))
    print("\n" + table.round(3).to_string())

    ConfusionMatrixDisplay(results["FireScope (full)"]["confusion"],
                           display_labels=["L0", "L1", "L2", "L3", "L4"]).plot(cmap="Blues")
    plt.title("FireScope severity (test clips)")
    plt.savefig(os.path.join(res, "confusion.png"), dpi=200, bbox_inches="tight")
    plt.close()

    pd.Series(clf.feature_importances_, index=fc.ALL_FEATURES).sort_values().plot.barh(
        figsize=(6, 4), title="Feature importance")
    plt.tight_layout()
    plt.savefig(os.path.join(res, "feature_importance.png"), dpi=200)
    plt.close()

    # Final model for the demo: train on ALL labelled clips.
    final = fc.train_severity(data, features=fc.ALL_FEATURES, alpha=args.alpha)
    joblib.dump(final, os.path.join(HERE, "models", "severity_gbm.joblib"))
    print("\nSaved results/ and models/severity_gbm.joblib")


if __name__ == "__main__":
    main()
