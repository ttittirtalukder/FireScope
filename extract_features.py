"""
Step 4: run the full pipeline on every video in videos/ and save one row of
features per processed frame to results/features.csv.

    python extract_features.py
    python extract_features.py --every 3        # faster: every 3rd frame

Already-processed clips are skipped, so you can add videos and rerun.
"""
import argparse
import os

import pandas as pd
from ultralytics import YOLO

import firescope_core as fc

HERE = os.path.dirname(os.path.abspath(__file__))
VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv", ".m4v")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--window", type=float, default=5.0)
    args = ap.parse_args()

    vdir = os.path.join(HERE, "videos")
    out = os.path.join(HERE, "results", "features.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    fire_model = YOLO(os.path.join(HERE, "models", "best.pt"))
    coco_model = YOLO("yolov8n.pt")       # person + oven from COCO pretraining

    done = set(pd.read_csv(out)["clip"]) if os.path.exists(out) else set()
    videos = sorted(v for v in os.listdir(vdir) if v.lower().endswith(VIDEO_EXT))
    print(f"{len(videos)} videos, {len(done)} already processed")

    for v in videos:
        if v in done:
            continue
        df = fc.process_video(os.path.join(vdir, v), fire_model, coco_model,
                              every_n=args.every, window_sec=args.window)
        df["clip"] = v
        df.to_csv(out, mode="a", header=not os.path.exists(out), index=False)
        print(f"{v}: {len(df)} frames, max rule level {df['rule_level'].max()}")
    print("Saved", out)


if __name__ == "__main__":
    main()
