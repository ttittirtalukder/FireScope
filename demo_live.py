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
    --mute               no alarm sound (level 2 chime, level 3-4 evacuation alarm)
    --no-popup           no pop-up warning windows

Video files, while playing: space = pause/play, 1 2 4 8 = speed, f / b = forward / back 10 s, m = mute alarm, q = quit.
"""
import argparse
import os
import time

import cv2
import numpy as np
from ultralytics import YOLO

import firescope_core as fc
from incidents import IncidentLogger, draw_zoom
from alarm import Alarm

COLORS = {0: (80, 175, 76), 1: (59, 235, 255), 2: (0, 165, 255), 3: (0, 69, 255), 4: (0, 0, 220)}


PLAIN = {0: "ALL FINE", 1: "SMALL FIRE - SOMEONE IS THERE", 2: "FIRE NOT WATCHED / GROWING",
         3: "FIRE SPREADING", 4: "ROOM ON FIRE"}


def _text(frame, txt, org, scale, color, thick):
    """Text with a dark outline so it stays readable on any background."""
    x, y = org
    d = max(1, int(round(scale)))               # same thickness, shifted copies: letters stay aligned
    for dx, dy in ((-d, -d), (d, d), (-d, d), (d, -d)):
        cv2.putText(frame, txt, (x + dx, y + dy), cv2.FONT_HERSHEY_DUPLEX, scale, (0, 0, 0), thick, cv2.LINE_AA)
    cv2.putText(frame, txt, org, cv2.FONT_HERSHEY_DUPLEX, scale, color, thick, cv2.LINE_AA)


def draw(frame, boxes, level, score, feats, fps):
    h, w = frame.shape[:2]
    k = max(0.6, w / 1280.0)                     # text grows with the video size
    th = max(1, int(round(2 * k)))
    for name, color in (("fire", (0, 0, 255)), ("smoke", (160, 160, 160)), ("person", (255, 160, 0)),
                        ("animal", (200, 120, 255))):
        for b in boxes.get(name, []):
            x1, y1, x2, y2, p = map(float, b)
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, th + 1)
            _text(frame, f"{name} {p:.2f}", (int(x1), max(int(25 * k), int(y1) - 8)), 0.7 * k, color, th)
    if boxes["stove"] is not None:
        x1, y1, x2, y2 = map(int, boxes["stove"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (200, 200, 0), th)
        _text(frame, "stove", (x1, y2 + int(28 * k)), 0.7 * k, (200, 200, 0), th)

    # ---- header: big level label + action ----
    c = COLORS[level]
    bar = int(125 * k)
    cv2.rectangle(frame, (0, 0), (w, bar), (25, 25, 25), -1)
    cv2.rectangle(frame, (0, 0), (int(14 * k), bar), c, -1)          # colour strip
    _text(frame, f"LEVEL {level}: {PLAIN[level]}", (int(28 * k), int(52 * k)), 1.45 * k, c, th + 1)
    _text(frame, f"{fc.ACTIONS[level]}   (score {score:.1f}/10)", (int(30 * k), int(100 * k)), 0.95 * k, c, th)

    info = (f"fire {feats['flame_area']:.3f}  smoke {feats['smoke_area']:.3f}  "
            f"on-stove {feats['stove_overlap']:.2f}  person {feats['person']}  "
            f"growth {feats['growth']:.3f}  alone {feats['unattended_sec']:.0f}s  {fps:.1f} FPS")
    _text(frame, info, (int(12 * k), h - int(14 * k)), 0.55 * k, (255, 255, 255), max(1, th - 1))


def draw_warning(frame, level, t, number="911"):
    """Flashing border + big warning box (level 2+). Drawn last, on top of everything."""
    h, w = frame.shape[:2]
    k = max(0.6, w / 1280.0)
    th = max(1, int(round(2 * k)))
    c = COLORS[level]
    flash_on = int(t * 2) % 2 == 0               # blinks twice a second
    if level >= 2 and flash_on:
        border = int(18 * k)
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), c, border)
        if level >= 3:
            l1 = "FIRE - EVACUATE NOW" if level == 3 else "FIRE EMERGENCY - GET OUT NOW"
            l2 = f"Use the nearest exit and call {number}"
        else:
            l1, l2 = "WARNING - CHECK THE KITCHEN", "Go back and put the fire out"
        s1, s2 = 2.0 * k, 1.05 * k
        (w1, h1), _ = cv2.getTextSize(l1, cv2.FONT_HERSHEY_DUPLEX, s1, th + 2)
        if w1 > 0.85 * w:                        # narrow video: shrink to fit
            f = 0.85 * w / w1
            s1, s2 = s1 * f, s2 * f
            (w1, h1), _ = cv2.getTextSize(l1, cv2.FONT_HERSHEY_DUPLEX, s1, th + 2)
        (w2, h2), _ = cv2.getTextSize(l2, cv2.FONT_HERSHEY_DUPLEX, s2, th)
        bw, bh = max(w1, w2) + int(80 * k), h1 + h2 + int(90 * k)
        x0, y0 = (w - bw) // 2, int(h * 0.62) - bh // 2
        x0, y0 = max(0, x0), max(0, y0)
        roi = frame[y0:y0 + bh, x0:x0 + bw]               # blend only the box, not the whole frame
        fill = np.empty_like(roi); fill[:] = (0, 0, 200) if level >= 3 else (0, 140, 255)
        cv2.addWeighted(fill, 0.85, roi, 0.15, 0, roi)
        cv2.rectangle(frame, (x0, y0), (x0 + bw, y0 + bh), (255, 255, 255), th + 1)
        _text(frame, l1, ((w - w1) // 2, y0 + int(35 * k) + h1), s1, (255, 255, 255), th + 2)
        _text(frame, l2, ((w - w2) // 2, y0 + int(65 * k) + h1 + h2), s2, (255, 255, 255), th)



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
    ap.add_argument("--mute", action="store_true", help="no alarm sound")
    ap.add_argument("--no-popup", action="store_true", help="no pop-up warning windows")
    ap.add_argument("--emergency-number", default="911")
    ap.add_argument("--max-width", type=int, default=1280,
                    help="shrink bigger videos to this width (much faster; detection quality is the same)")
    ap.add_argument("--alert-dialog", action="store_true", help="macOS: use a big alert box instead of a banner")
    ap.add_argument("--imgsz", type=int, default=640,
                    help="fire model input size: 640 fast, 1280 catches small/early flames (wide or 360 cameras)")
    ap.add_argument("--conf", type=float, default=None,
                    help="confidence needed for fire/smoke (default 0.35); 0.25 = earlier but more false alarms")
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
                                tuple(args.stove) if args.stove else None,
                                imgsz=args.imgsz, conf_fire=args.conf)
    smoother = fc.Smoother(hold=15)
    is_file = not isinstance(src, int)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 0
    out_fps = src_fps if (is_file and src_fps > 0) else 15.0
    logger = IncidentLogger(args.incidents, source_name=str(args.source),
                            start_level=args.start_level, end_calm_sec=args.calm, fps_hint=out_fps)
    alarm = Alarm(sound=not args.mute, popup=not args.no_popup, emergency_number=args.emergency_number,
                  dialog=args.alert_dialog)
    t0 = time.time()

    try:
        loop(cap, analyzer, smoother, clf, logger, args, is_file, out_fps, t0, alarm)
    except KeyboardInterrupt:
        pass
    finally:
        alarm.close()
        cap.release()
        cv2.destroyAllWindows()
        report = logger.finish()
        print(f"\nIncident log: {logger.csv_path}\nReport:       {report}")
        if not args.no_open:
            import webbrowser
            webbrowser.open("file://" + os.path.abspath(report))


SEEK = {"frac": None, "drag": False, "bar": None}   # filled by the mouse, read by the loop


def _on_mouse(event, x, y, flags, param):
    """Click or drag on the bar at the bottom to jump to that point in the video."""
    bar = SEEK["bar"]
    if bar is None:
        return
    x0, x1, y0, y1 = bar
    inside = x0 - 10 <= x <= x1 + 10 and y0 - 18 <= y <= y1 + 18
    if event == cv2.EVENT_LBUTTONDOWN and inside:
        SEEK["drag"] = True
    if event == cv2.EVENT_LBUTTONUP:
        SEEK["drag"] = False
    if SEEK["drag"] and event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONUP):
        SEEK["frac"] = min(1.0, max(0.0, (x - x0) / max(1, x1 - x0)))
    elif event == cv2.EVENT_LBUTTONUP and inside:
        SEEK["frac"] = min(1.0, max(0.0, (x - x0) / max(1, x1 - x0)))


def draw_seekbar(frame, t, total_sec):
    """YouTube-style progress bar along the bottom (not saved to --save video)."""
    h, w = frame.shape[:2]
    k = max(0.6, w / 1280.0)
    pad, thick = int(24 * k), max(4, int(7 * k))
    x0, x1 = pad, w - pad
    y = h - int(46 * k)                                   # above the feature line at the very bottom
    band = frame[h - int(82 * k):h - int(32 * k), :]
    band[:] = (band * 0.45).astype(frame.dtype)           # darken behind the bar
    frac = min(1.0, t / total_sec) if total_sec > 0 else 0.0
    xp = int(x0 + frac * (x1 - x0))
    cv2.rectangle(frame, (x0, y - thick // 2), (x1, y + thick // 2), (110, 110, 110), -1)
    cv2.rectangle(frame, (x0, y - thick // 2), (xp, y + thick // 2), (40, 40, 235), -1)
    cv2.circle(frame, (xp, y), int(thick * 1.3), (40, 40, 235), -1, cv2.LINE_AA)
    label = f"{int(t // 60)}:{int(t % 60):02d} / {int(total_sec // 60)}:{int(total_sec % 60):02d}"
    cv2.putText(frame, label, (x0, y - int(14 * k)), cv2.FONT_HERSHEY_DUPLEX, 0.6 * k, (255, 255, 255),
                max(1, int(1.5 * k)), cv2.LINE_AA)
    SEEK["bar"] = (x0, x1, y - thick, y + thick)


def reset_after_jump(analyzer, smoother, args):
    """After a jump, forget the last 5 s: they belong to another part of the video."""
    analyzer.tracker = fc.TemporalTracker(args.window)
    smoother.level, smoother.calm = 0, 0


def loop(cap, analyzer, smoother, clf, logger, args, is_file, out_fps, t0, alarm):
    writer = None
    last, fps, frame_idx = time.time(), 0.0, 0
    speed, paused, step_once = 1, False, False
    total_sec = (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / out_fps if is_file else 0
    cv2.namedWindow("FireScope")
    if is_file:
        cv2.setMouseCallback("FireScope", _on_mouse)
        print("Keys: space = pause/play   1 2 4 8 = speed   f = forward 10 s   b = back 10 s   m = mute   q = quit")
        print("Mouse: click or drag the bar at the bottom of the video to jump to that point")
    while True:
        if is_file and SEEK["frac"] is not None:          # a click on the bar
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(SEEK["frac"] * max(0, total_sec * out_fps - 1)))
            SEEK["frac"] = None
            reset_after_jump(analyzer, smoother, args)
            if paused:                                    # show the new spot, then stay paused
                paused, step_once = False, True
        if paused:
            key = cv2.waitKey(50) & 0xFF
            if key == ord(" "):
                paused = False
            elif key == ord("q"):
                break
            continue
        for _ in range(speed - 1):               # fast-forward: skip frames
            cap.grab()
        ok, frame = cap.read()
        if not ok:
            break
        if args.max_width and frame.shape[1] > args.max_width:   # 4K video -> 1280 wide: same detections, far faster
            f = args.max_width / frame.shape[1]
            if frame_idx == 0 and analyzer.stove_roi:
                analyzer.stove_roi = tuple(v * f for v in analyzer.stove_roi)
            frame = cv2.resize(frame, (args.max_width, int(frame.shape[0] * f)), interpolation=cv2.INTER_AREA)
        # video files: use video time, so incident times match the video
        t = cap.get(cv2.CAP_PROP_POS_FRAMES) / out_fps if is_file else time.time() - t0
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
        alarm.update(level)
        if not args.no_zoom:
            draw_zoom(frame, clean, boxes["fire"], boxes["smoke"],
                      top=int(125 * max(0.6, frame.shape[1] / 1280.0)) + 10)   # below the header
        draw_warning(frame, level, t, args.emergency_number)
        if logger.active is not None:
            k = max(0.6, frame.shape[1] / 1280.0)
            cv2.circle(frame, (frame.shape[1] - int(30 * k), int(30 * k)), int(12 * k), (0, 0, 255), -1)
            cv2.putText(frame, "REC " + logger.active["id"], (frame.shape[1] - int(290 * k), int(40 * k)),
                        cv2.FONT_HERSHEY_DUPLEX, 0.75 * k, (0, 0, 255), max(1, int(2 * k)), cv2.LINE_AA)
        logger.update(t, level, score, feats, frame)

        if args.save:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (w, h))
            writer.write(frame)
        if is_file:
            draw_seekbar(frame, t, total_sec)
            k = max(0.6, frame.shape[1] / 1280.0)
            cv2.putText(frame, f"{speed}x   {int(t // 60)}:{int(t % 60):02d}", (frame.shape[1] - int(230 * k), int(100 * k)),
                        cv2.FONT_HERSHEY_DUPLEX, 0.9 * k, (255, 255, 255), max(1, int(2 * k)), cv2.LINE_AA)
        cv2.imshow("FireScope", frame)
        if step_once:
            paused, step_once = True, False
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("m"):
            alarm.toggle_mute()
        if is_file:
            if key == ord(" "):
                paused = True
            elif key in (ord("1"), ord("2"), ord("4"), ord("8")):
                speed = int(chr(key))
            elif key in (ord("f"), ord("b")):
                pos = cap.get(cv2.CAP_PROP_POS_FRAMES)
                step = 10 * out_fps * (1 if key == ord("f") else -1)
                cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, pos + step))
                reset_after_jump(analyzer, smoother, args)
    if writer:
        writer.release()


if __name__ == "__main__":
    main()
