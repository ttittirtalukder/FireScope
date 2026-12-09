"""
Step 2: prepare the D-Fire dataset for YOLO training.

1. Download the Kaggle copy of D-Fire (linked from github.com/gaiasd/DFireDataset):
   kaggle.com/datasets/sayedgamal99/smoke-fire-detection-yolo  ->  "Download"
2. Unzip it into  data/dfire/  inside this project.
3. Run:  python prepare_data.py

It finds the train / val / test folders, makes a validation split if there is
none, reads the class names, and writes data/data.yaml.
"""
import glob
import os
import random
import shutil
from collections import Counter

import yaml

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "dfire")


def find(split):
    hits = sorted(glob.glob(os.path.join(ROOT, "**", split, "images"), recursive=True))
    return hits[0] if hits else None


def main():
    if not os.path.isdir(ROOT):
        raise SystemExit(f"Put the unzipped dataset in {ROOT} first.")

    train, test = find("train"), find("test")
    val = find("val") or find("valid")
    if train is None:
        raise SystemExit("No train/images folder found. Check how the zip unpacked.")

    if val is None:                       # move 10% of train into a val split
        random.seed(0)
        val = os.path.join(ROOT, "val", "images")
        val_lbl = os.path.join(ROOT, "val", "labels")
        os.makedirs(val), os.makedirs(val_lbl)
        imgs = sorted(os.listdir(train))
        random.shuffle(imgs)
        for name in imgs[: len(imgs) // 10]:
            shutil.move(os.path.join(train, name), os.path.join(val, name))
            lbl = os.path.splitext(name)[0] + ".txt"
            src = os.path.join(train.replace("images", "labels"), lbl)
            if os.path.exists(src):
                shutil.move(src, os.path.join(val_lbl, lbl))
    if test is None:
        test = val

    names = {0: "smoke", 1: "fire"}
    for yf in glob.glob(os.path.join(ROOT, "**", "*.yaml"), recursive=True):
        n = (yaml.safe_load(open(yf)) or {}).get("names")
        if n:
            names = dict(enumerate(n)) if isinstance(n, list) else {int(k): v for k, v in n.items()}
            break

    cnt = Counter()
    for f in glob.glob(os.path.join(train.replace("images", "labels"), "*.txt"))[:3000]:
        for line in open(f):
            if line.strip():
                cnt[int(line.split()[0])] += 1

    out = os.path.join(os.path.dirname(ROOT), "data.yaml")
    yaml.safe_dump({"train": train, "val": val, "test": test, "names": names}, open(out, "w"), sort_keys=False)
    for split, p in (("train", train), ("val", val), ("test", test)):
        print(f"{split:5s} {len(os.listdir(p)):6d} images  {p}")
    print("class names:", names, "  label counts (sample):", dict(cnt))
    print("wrote", out)


if __name__ == "__main__":
    main()
