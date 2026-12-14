"""
Shorten long videos (keeps the start of each, so your labels still line up).

    python clip_videos.py videos/nf03_nyc_sunset_cityscape.mp4 --end 120
    python clip_videos.py videos/nf03_nyc_sunset_cityscape.mp4 videos/nf04_people_walking_cats.mp4 --end 120

- The original is moved to videos/_originals/ (not deleted, and not scanned by the other scripts).
- The clipped video keeps the same name.
- Its old rows are removed from results/features.csv, so extract_features.py redoes it.
- Labels after the new end are simply ignored by evaluate_levels.py.
"""
import argparse
import os
import shutil

import cv2
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def clip(path, end_sec):
    orig_dir = os.path.join(os.path.dirname(path), "_originals")
    os.makedirs(orig_dir, exist_ok=True)
    orig = os.path.join(orig_dir, os.path.basename(path))
    if os.path.exists(orig):
        print(f"{path}: already clipped once (original is in {orig_dir}); clipping the original again")
    else:
        shutil.move(path, orig)

    cap = cv2.VideoCapture(orig)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    n_max, n = int(end_sec * fps), 0
    while n < n_max:
        ok, frame = cap.read()
        if not ok:
            break
        out.write(frame)
        n += 1
    cap.release()
    out.release()
    print(f"{path}: kept the first {n / fps:.0f} s")


def drop_features(clip_name):
    f = os.path.join(HERE, "results", "features.csv")
    if not os.path.exists(f):
        return
    df = pd.read_csv(f)
    if clip_name in set(df["clip"]):
        df[df["clip"] != clip_name].to_csv(f, index=False)
        print(f"  removed its old rows from results/features.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--end", type=float, default=120.0, help="keep the first N seconds (default 120)")
    args = ap.parse_args()
    for v in args.videos:
        if not os.path.exists(v):
            print(f"{v}: not found, skipped")
            continue
        clip(v, args.end)
        drop_features(os.path.basename(v))
    print("Next: python extract_features.py  (only redoes what is missing)")


if __name__ == "__main__":
    main()
