"""
Step 2 (multi-dataset): merge several YOLO-format datasets into one training
set with exactly two classes: 0 = smoke, 1 = fire.

Put each unzipped dataset in its own folder under data/, e.g.
    data/dfire/          (D-Fire, Kaggle copy)
    data/homefire/       (Kaggle pengbo00/home-fire-dataset)
    data/kitchen/        (Roboflow export, format "YOLOv8")
    data/figshare/       (if it is YOLO format)
then run:
    python merge_datasets.py                    # merge every folder in data/
    python merge_datasets.py dfire homefire     # only these

How classes are mapped: a class whose name contains "fire" or "flame" -> fire,
"smoke" -> smoke, anything else is dropped (its boxes are removed; the image
stays as a negative example). The mapping is printed: CHECK IT.
Each dataset's own train/val/test split is kept; a dataset with no val or
test gets 10% / 10% of its train images moved there.
Writes data/merged/ and data/data.yaml (used by train_detector.py).
"""
import argparse
import glob
import os
import random
import shutil
from collections import Counter, defaultdict

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(DATA, "merged")
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
SPLIT_ALIASES = {"train": "train", "val": "val", "valid": "val", "validation": "val", "test": "test"}


def target_class(name):
    n = str(name).lower()
    if "smoke" in n:
        return 0
    if "fire" in n or "flame" in n:
        return 1
    return None


def read_names(root):
    for yf in sorted(glob.glob(os.path.join(root, "**", "*.yaml"), recursive=True)):
        try:
            n = (yaml.safe_load(open(yf)) or {}).get("names")
        except Exception:
            continue
        if n:
            return dict(enumerate(n)) if isinstance(n, list) else {int(k): v for k, v in n.items()}, yf
    classes_txt = glob.glob(os.path.join(root, "**", "classes.txt"), recursive=True)
    if classes_txt:
        lines = [l.strip() for l in open(classes_txt[0]) if l.strip()]
        return dict(enumerate(lines)), classes_txt[0]
    return None, None


def find_splits(root):
    """Return {split: images_dir}. Handles <split>/images and images/<split>."""
    found = {}
    for d in glob.glob(os.path.join(root, "**", "images"), recursive=True):
        parent = os.path.basename(os.path.dirname(d)).lower()
        if parent in SPLIT_ALIASES:
            found.setdefault(SPLIT_ALIASES[parent], d)
        for sub in os.listdir(d):
            if sub.lower() in SPLIT_ALIASES and os.path.isdir(os.path.join(d, sub)):
                found.setdefault(SPLIT_ALIASES[sub.lower()], os.path.join(d, sub))
    return found


def label_path_for(img_path):
    p = img_path.replace(f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}")
    return os.path.splitext(p)[0] + ".txt"


def link_or_copy(src, dst):
    try:
        os.link(src, dst)          # no extra disk space on the same drive
    except OSError:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*", help="folder names under data/ (default: all)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed)

    names_all = args.datasets or sorted(
        d for d in os.listdir(DATA)
        if os.path.isdir(os.path.join(DATA, d)) and d not in ("merged",) and not d.startswith(".")
    )
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    for s in ("train", "val", "test"):
        os.makedirs(os.path.join(OUT, s, "images"))
        os.makedirs(os.path.join(OUT, s, "labels"))

    summary = defaultdict(Counter)
    for ds in names_all:
        root = os.path.join(DATA, ds)
        names, src = read_names(root)
        splits = find_splits(root)
        if not splits:
            print(f"[skip] {ds}: no images/ folders found (is it YOLO format?)")
            continue
        if names is None:
            print(f"[warn] {ds}: no class names found; assuming 0 = smoke, 1 = fire")
            names = {0: "smoke", 1: "fire"}
        mapping = {k: target_class(v) for k, v in names.items()}
        print(f"\n{ds}  (names from {os.path.relpath(src, HERE) if src else 'default'})")
        for k, v in names.items():
            t = mapping[k]
            print(f"   {k}: {v!s:20s} -> {'smoke' if t == 0 else 'fire' if t == 1 else 'DROPPED'}")
        if not any(t is not None for t in mapping.values()):
            print(f"[skip] {ds}: no fire or smoke class")
            continue

        items = {s: sorted(f for f in glob.glob(os.path.join(d, "*")) if f.lower().endswith(IMG_EXT))
                 for s, d in splits.items()}
        train = items.get("train", [])
        random.shuffle(train)
        if "val" not in items:
            n = len(train) // 10
            items["val"], train = train[:n], train[n:]
        if "test" not in items:
            n = len(train) // 10
            items["test"], train = train[:n], train[n:]
        items["train"] = train

        for split, files in items.items():
            for img in files:
                base = f"{ds}__{os.path.basename(img)}"
                link_or_copy(img, os.path.join(OUT, split, "images", base))
                lines = []
                lp = label_path_for(img)
                if os.path.exists(lp):
                    for line in open(lp):
                        parts = line.split()
                        if len(parts) >= 5 and parts[0].lstrip("-").isdigit():
                            t = mapping.get(int(parts[0]))
                            if t is not None:
                                lines.append(" ".join([str(t)] + parts[1:5]))
                                summary[ds][f"{split}_{'smoke' if t == 0 else 'fire'}_boxes"] += 1
                with open(os.path.join(OUT, split, "labels", os.path.splitext(base)[0] + ".txt"), "w") as f:
                    f.write("\n".join(lines) + ("\n" if lines else ""))
                summary[ds][f"{split}_images"] += 1

    yaml.safe_dump({
        "path": OUT,
        "train": os.path.join(OUT, "train", "images"),
        "val": os.path.join(OUT, "val", "images"),
        "test": os.path.join(OUT, "test", "images"),
        "names": {0: "smoke", 1: "fire"},
    }, open(os.path.join(DATA, "data.yaml"), "w"), sort_keys=False)

    print("\nMerged dataset:")
    for ds, c in summary.items():
        print(f"  {ds:12s} train {c['train_images']:6d}  val {c['val_images']:5d}  test {c['test_images']:5d}  "
              f"fire boxes {sum(v for k, v in c.items() if 'fire_boxes' in k):6d}  "
              f"smoke boxes {sum(v for k, v in c.items() if 'smoke_boxes' in k):6d}")
    print("Wrote data/merged/ and data/data.yaml")


if __name__ == "__main__":
    main()
