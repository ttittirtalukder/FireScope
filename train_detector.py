"""
Step 3: fine-tune YOLOv8n on fire and smoke.

    python train_detector.py --quick        # first result (random 30% subset, 15 epochs)
    caffeinate -i python train_detector.py  # full run; caffeinate keeps the Mac awake
    python train_detector.py                # full run for the paper
    python train_detector.py --finetune --quick --epochs 10   # after adding hard negatives

Uses the Apple GPU (mps) on M1-M4 Macs, an NVIDIA GPU (cuda) if present,
otherwise the CPU (slow: use --quick, or train in Colab instead).
Saves models/best.pt and prints test mAP for the paper.
"""
import argparse
import glob
import os
import random
import shutil

import torch
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))


def pick_device():
    if torch.cuda.is_available():
        return "0"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def make_random_subset(data_yaml, share, seed=0):
    """YOLO's own `fraction` takes the FIRST n images in name order, which in
    D-Fire is mostly one image type. Pick a random sample instead."""
    import yaml
    cfg = yaml.safe_load(open(data_yaml))
    imgs = sorted(f for f in glob.glob(os.path.join(cfg["train"], "*"))
                  if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")))
    random.Random(seed).shuffle(imgs)
    neg = [f for f in imgs if os.path.basename(f).startswith("hardneg__")]
    rest = [f for f in imgs if f not in set(neg)]
    pick = neg + rest[: max(1, int(len(rest) * share))]   # always keep every hard negative
    txt = os.path.join(os.path.dirname(data_yaml), "train_subset.txt")
    open(txt, "w").write("\n".join(pick) + "\n")
    cfg["train"] = txt
    out = os.path.join(os.path.dirname(data_yaml), "data_quick.yaml")
    yaml.safe_dump(cfg, open(out, "w"), sort_keys=False)
    print(f"Quick mode: random {len(pick)} of {len(imgs)} train images ({len(neg)} hard negatives, all kept)")
    return out


def check_labels(data_yaml):
    """Print how many train images have a label file with boxes."""
    import yaml
    cfg = yaml.safe_load(open(data_yaml))
    imgs = glob.glob(os.path.join(cfg["train"], "*"))
    with_boxes = 0
    for im in imgs:
        lp = os.path.splitext(im.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep))[0] + ".txt"
        if os.path.exists(lp) and os.path.getsize(lp) > 0:
            with_boxes += 1
    print(f"Label check: {with_boxes} of {len(imgs)} train images have boxes "
          f"({100 * with_boxes / max(1, len(imgs)):.0f}%; D-Fire should be about 54%)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--subset", type=float, default=0.3, help="share of train images in --quick mode")
    ap.add_argument("--finetune", action="store_true",
                    help="start from models/best.pt (kept as models/best_before_finetune.pt) instead of yolov8n.pt")
    args = ap.parse_args()

    device = args.device or pick_device()
    epochs = args.epochs or (15 if args.quick else 60)
    print(f"Training on {device} for {epochs} epochs ({'quick' if args.quick else 'full'})")
    check_labels(os.path.join(HERE, "data", "data.yaml"))
    if device == "cpu" and not args.quick:
        print("Warning: full training on CPU can take a day or more. Consider --quick or Colab.")

    data = os.path.join(HERE, "data", "data.yaml")
    train_data = data
    if args.quick:
        train_data = make_random_subset(data, args.subset)
    start, extra, run_name = "yolov8n.pt", {}, "fire_yolov8n"
    if args.finetune:
        cur = os.path.join(HERE, "models", "best.pt")
        backup = os.path.join(HERE, "models", "best_before_finetune.pt")
        if not os.path.exists(backup):
            shutil.copy(cur, backup)
        start, run_name = backup, "fire_yolov8n_ft"
        extra = dict(lr0=0.002, warmup_epochs=1)     # gentle: adjust, don't relearn
        print(f"Fine-tuning from {os.path.relpath(backup, HERE)}")
    YOLO(start).train(
        data=train_data,
        epochs=epochs,
        imgsz=640 if not (args.quick and device == "cpu") else 416,
        batch=16, patience=10, seed=0, device=device, workers=4,
        deterministic=False,      # silences the harmless MPS warnings
        project=os.path.join(HERE, "runs"), name=run_name, exist_ok=True, **extra,
    )

    best = os.path.join(HERE, "runs", run_name, "weights", "best.pt")
    os.makedirs(os.path.join(HERE, "models"), exist_ok=True)
    shutil.copy(best, os.path.join(HERE, "models", "best.pt"))

    m = YOLO(best).val(data=data, split="test", device=device)
    print(f"\nTEST  mAP@0.5 = {m.box.map50:.3f}   mAP@0.5:0.95 = {m.box.map:.3f}")
    for i, name in YOLO(best).names.items():
        print(f"  {name:6s} AP@0.5 = {m.box.ap50[i]:.3f}")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "detector_metrics.txt"), "w") as f:
        f.write(f"mAP50 {m.box.map50:.4f}\nmAP50-95 {m.box.map:.4f}\n")
    print("Saved models/best.pt and results/detector_metrics.txt")


if __name__ == "__main__":
    main()