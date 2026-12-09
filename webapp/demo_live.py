"""
FireScope live demo (run on your laptop, not Colab).

Usage:
    python demo_live.py --source 0                 # laptop webcam
    python demo_live.py --source 1                 # phone-as-webcam (DroidCam/Camo)
    python demo_live.py --source fire_clip.mp4     # a video file
    python demo_live.py --source 0 --stove 200 250 450 400   # fixed stove box
    python demo_live.py --source clip.mp4 --save demo_out.mp4

Needs in the same folder: firescope_core.py, best.pt (your fine-tuned
fire/smoke model). Optional: severity_gbm.joblib (trained classifier);
without it the rule-based severity is used.
Press q to quit.
"""
import argparse
import os
import time

import cv2
import numpy as np
from ultralytics import YOLO

import firescope_core as fc

COLORS = {0: (80, 175, 76), 1: (59, 235, 255), 2: (0, 165, 255), 3: (0, 69, 255), 4: (0, 0, 220)}


def draw(frame, boxes, level, score, feats, fps):
    for name, color in (("fire", (0, 0, 255)), ("smoke", (160, 160, 160)), ("person", (255, 160, 0))):
        for b in boxes[name]:
            x1, y1, x2, y2, p = map(float, b)
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            cv2.putText(frame, f"{name} {p:.2f}", (int(x1), int(y1) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    if boxes["stove"] is not None:
        x1, y1, x2, y2 = map(int, boxes["stove"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (200, 200, 0), 1)
        cv2.putText(frame, "stove", (x1, y2 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 0), 1)

    h, w = frame.shape[:2]
    c = COLORS[level]
    cv2.rectangle(frame, (0, 0), (w, 70), (30, 30, 30), -1)
    cv2.putText(frame, f"{fc.LEVEL_NAMES[level]}   score {score:.1f}/10", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, c, 2)
    cv2.putText(frame, fc.ACTIONS[level], (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.65, c, 2)
    info = (f"flame {feats['flame_area']:.3f}  smoke {feats['smoke_area']:.3f}  "
            f"on-stove {feats['stove_overlap']:.2f}  person {feats['person']}  "
            f"growth {feats['growth']:.3f}  unattended {feats['unattended_sec']:.0f}s  "
            f"{fps:.1f} FPS")
    cv2.putText(frame, info, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0")
    ap.add_argument("--fire-model", default="best.pt")
    ap.add_argument("--coco-model", default="yolov8n.pt")
    ap.add_argument("--severity", default="severity_gbm.joblib")
    ap.add_argument("--stove", nargs=4, type=float, default=None, metavar=("X1", "Y1", "X2", "Y2"))
    ap.add_argument("--window", type=float, default=5.0)
    ap.add_argument("--save", default=None)
    args = ap.parse_args()

    src = int(args.source) if args.source.isdigit() else args.source
    fire_model = YOLO(args.fire_model)
    coco_model = YOLO(args.coco_model)
    clf = None
    if os.path.exists(args.severity):
        import joblib
        clf = joblib.load(args.severity)
        print("Using trained severity classifier:", args.severity)
    else:
        print("No classifier found; using rule-based severity.")

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Could not open source {args.source}")
    analyzer = fc.FrameAnalyzer(fire_model, coco_model, args.window,
                                tuple(args.stove) if args.stove else None)
    smoother = fc.Smoother(hold=15)
    writer = None
    t0, last = time.time(), time.time()
    fps = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = time.time() - t0
        feats, boxes = analyzer.analyze(frame, t)

        if clf is not None:
            proba = clf.predict_proba(np.array([[feats[k] for k in fc.ALL_FEATURES]]))[0]
            raw = int(clf.classes_[np.argmax(proba)])
            score = fc.score_from_proba(proba, clf.classes_)
        else:
            raw = fc.rule_severity(feats)
            score = fc.score_from_level(raw)
        level = smoother.update(raw)
        score = max(score, fc.score_from_level(level) - 1.0) if level > raw else score

        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6))
        last = now
        draw(frame, boxes, level, score, feats, fps)

        if args.save:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), 15, (w, h))
            writer.write(frame)
        cv2.imshow("FireScope", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
