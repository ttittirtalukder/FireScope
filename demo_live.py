"""
FireScope live demo (run on your laptop, not Colab).

Usage:
    python demo_live.py --source 0                 # laptop webcam
    python demo_live.py --source 1                 # phone-as-webcam (DroidCam/Camo)
    python demo_live.py --source fire_clip.mp4     # a video file
    python demo_live.py --source 0 --stove 200 250 450 400   # fixed stove box
    python demo_live.py --source videos/clip.mp4 --save outputs/demo.mp4

Needs models/best.pt (from train_detector.py). Optional:
models/severity_gbm.joblib (from train_severity.py); without it the
rule-based severity is used.
Press q to quit.

Every fire incident is logged to outputs/incidents/: snapshots (first
detection + peak), a video clip that starts a few seconds BEFORE detection,
a row in incidents.csv, and report.html (opened automatically at the end).
    --no-zoom            hide the fire close-up window
    --start-level 1      level that opens an incident (default 1)
    --calm 10            seconds below that level before it closes
"""
import argparse
import os
import time

import cv2
import numpy as np
from ultralytics import YOLO

import firescope_core as fc
from incidents import IncidentLogger, draw_zoom

COLORS = {0: (80, 175, 76), 1: (59, 235, 255), 2: (0, 165, 255), 3: (0, 69, 255), 4: (0, 0, 220)}


def draw(frame, boxes, level, score, feats, fps):
    for name, color in (("fire", (0, 0, 255)), ("smoke", (160, 160, 160)), ("person", (255, 160, 0)),
                        ("animal", (200, 120, 255))):
        for b in boxes.get(name, []):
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
    ap.add_argument("--fire-model", default="models/best.pt")
    ap.add_argument("--coco-model", default="yolov8n.pt")
    ap.add_argument("--severity", default="models/severity_gbm.joblib")
    ap.add_argument("--stove", nargs=4, type=float, default=None, metavar=("X1", "Y1", "X2", "Y2"))
    ap.add_argument("--window", type=float, default=5.0)
    ap.add_argument("--save", default=None)
    ap.add_argument("--no-zoom", action="store_true")
    ap.add_argument("--incidents", default="outputs/incidents")
    ap.add_argument("--start-level", type=int, default=1)
    ap.add_argument("--calm", type=float, default=10.0)
    ap.add_argument("--no-open", action="store_true", help="do not open the report at the end")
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
    is_file = not isinstance(src, int)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 0
    out_fps = src_fps if (is_file and src_fps > 0) else 15.0
    logger = IncidentLogger(args.incidents, source_name=str(args.source),
                            start_level=args.start_level, end_calm_sec=args.calm, fps_hint=out_fps)
    t0 = time.time()

    try:
        loop(cap, analyzer, smoother, clf, logger, args, is_file, out_fps, t0)
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
        report = logger.finish()
        print(f"\nIncident log: {logger.csv_path}\nReport:       {report}")
        if not args.no_open:
            import webbrowser
            webbrowser.open("file://" + os.path.abspath(report))


def loop(cap, analyzer, smoother, clf, logger, args, is_file, out_fps, t0):
    writer = None
    last, fps, frame_idx = time.time(), 0.0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        # video files: use video time, so incident times match the video
        t = frame_idx / out_fps if is_file else time.time() - t0
        frame_idx += 1
        clean = frame.copy()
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
        if not args.no_zoom:
            draw_zoom(frame, clean, boxes["fire"], boxes["smoke"])
        if logger.active is not None:
            cv2.circle(frame, (frame.shape[1] - 20, 20), 8, (0, 0, 255), -1)   # recording dot
            cv2.putText(frame, "REC " + logger.active["id"], (frame.shape[1] - 200, 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        logger.update(t, level, score, feats, frame)

        if args.save:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (w, h))
            writer.write(frame)
        cv2.imshow("FireScope", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    if writer:
        writer.release()


if __name__ == "__main__":
    main()