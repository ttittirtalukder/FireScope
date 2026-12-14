"""
Label frames for the severity evaluation (Table V).

Shows frames from every video in videos/, one at a time, WITHOUT any
FireScope boxes or levels, so your labels are not influenced by the model.
Press 0-4 for the level you would give as a careful person watching the
video up to that moment.

    python label_frames.py                        # every 2 s, up to 80 per video
    python label_frames.py --every-sec 1 --max-per-clip 60
    python label_frames.py --clips nist_kitchen.mp4 kitchen_fire_02.mp4

Keys
    0 1 2 3 4   give this frame that level (saved immediately)
    s           unsure: skip this frame (it is left out of the evaluation)
    p           replay the 5 seconds before this frame
    b           go back one frame and change its label
    q / Esc     save and quit (run again later to continue where you left off)

Output: labels_frames.csv  (clip, t, level, labelled_at). Unsure = -1.
"""
import argparse
import csv
import datetime as dt
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm")

RUBRIC = [
    ("L0", "No fire, or a normal controlled flame", "(gas burner, candle, steam, toast smoke)"),
    ("L1", "Small unwanted flame, someone is there", "(pan flare, small grease flame)"),
    ("L2", "Small fire with NOBODY there, or", "clearly growing"),
    ("L3", "Fire spreading past the pan/stove,", "or thick smoke filling part of the room"),
    ("L4", "Large part of the room burning", "(flashover / room involvement)"),
]
COLORS = [(80, 200, 80), (60, 200, 230), (0, 165, 255), (0, 90, 255), (40, 40, 230)]
FIELDS = ["clip", "t", "level", "labelled_at"]


def sample_times(duration, every_sec, max_n):
    ts = np.arange(0.0, max(duration - 0.05, 0.0), every_sec)
    if len(ts) > max_n:
        ts = ts[np.linspace(0, len(ts) - 1, max_n).round().astype(int)]
    return [round(float(t), 2) for t in ts]


def video_info(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    return fps, n / fps if fps else 0.0


def read_at(cap, fps, t):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
    ok, frame = cap.read()
    return frame if ok else None


def fit(frame, max_w=1100, max_h=720):
    h, w = frame.shape[:2]
    k = min(max_w / w, max_h / h, 1.0)
    return cv2.resize(frame, (int(w * k), int(h * k))) if k < 1 else frame


def compose(frame, clip, t, done, total, current=None):
    """Frame on the left, rubric and progress on the right."""
    img = fit(frame)
    h, w = img.shape[:2]
    panel_w = 470
    canvas = np.full((max(h, 620), w + panel_w, 3), 24, np.uint8)
    canvas[:h, :w] = img
    x = w + 20
    put = lambda txt, y, scale=0.55, col=(235, 235, 235), th=1: cv2.putText(
        canvas, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)
    put(f"{clip}", 34, 0.55, (200, 200, 200))
    put(f"t = {t:6.1f} s      frame {done + 1} of {total}", 62, 0.55, (200, 200, 200))
    y = 110
    for i, (lv, a, b) in enumerate(RUBRIC):
        put(f"{i}  {lv}", y, 0.75, COLORS[i], 2)
        put(a, y + 26, 0.5)
        put(b, y + 48, 0.5, (170, 170, 170))
        y += 82
    put("p replay 5 s   s unsure   b back   q quit", y + 10, 0.5, (170, 170, 170))
    if current is not None:
        msg = "unsure" if current < 0 else f"current label: L{current}"
        put(msg, y + 42, 0.6, (255, 255, 255), 2)
    # progress bar
    cv2.rectangle(canvas, (0, canvas.shape[0] - 6), (int((done / max(total, 1)) * canvas.shape[1]), canvas.shape[0]),
                  (0, 140, 255), -1)
    return canvas


def replay(cap, fps, t, clip, done, total, win):
    start = max(0.0, t - 5.0)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(start * fps))
    step = max(1, int(fps / 15))          # show about 15 frames per second of video
    i = int(start * fps)
    while i <= int(t * fps):
        ok, fr = cap.read()
        if not ok:
            break
        if (i - int(start * fps)) % step == 0:
            cv2.imshow(win, compose(fr, clip, i / fps, done, total))
            if cv2.waitKey(30) & 0xFF in (ord("q"), 27):
                break
        i += 1


def load(path):
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return {(r["clip"], float(r["t"])): r for r in csv.DictReader(f)}


def save(path, labels):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for k in sorted(labels):
            w.writerow(labels[k])
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default=os.path.join(HERE, "videos"))
    ap.add_argument("--clips", nargs="*", help="only these files from the videos folder")
    ap.add_argument("--every-sec", type=float, default=2.0, help="one frame every N seconds of video")
    ap.add_argument("--max-per-clip", type=int, default=80)
    ap.add_argument("--out", default=os.path.join(HERE, "labels_frames.csv"))
    args = ap.parse_args()

    clips = args.clips or sorted(v for v in os.listdir(args.videos) if v.lower().endswith(VIDEO_EXT))
    queue = []
    for c in clips:
        fps, dur = video_info(os.path.join(args.videos, c))
        ts = sample_times(dur, args.every_sec, args.max_per_clip)
        print(f"{c}: {dur:.0f} s, {len(ts)} frames to label")
        queue += [(c, t) for t in ts]

    labels = load(args.out)
    total = len(queue)
    i = next((k for k, q in enumerate(queue) if q not in labels), total)
    print(f"{total} frames in all, {i} already labelled. Saving to {args.out}")

    win = "FireScope labelling"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    caps = {}
    while i < total:
        clip, t = queue[i]
        if clip not in caps:
            for c in caps.values():
                c.release()
            path = os.path.join(args.videos, clip)
            caps = {clip: cv2.VideoCapture(path)}
            fps = caps[clip].get(cv2.CAP_PROP_FPS) or 25.0
        frame = read_at(caps[clip], fps, t)
        if frame is None:
            i += 1
            continue
        cur = labels.get((clip, t))
        cv2.imshow(win, compose(frame, clip, t, i, total, int(cur["level"]) if cur else None))
        key = cv2.waitKey(0) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("p"):
            replay(caps[clip], fps, t, clip, i, total, win)
            continue
        if key == ord("b"):
            i = max(0, i - 1)
            continue
        if key in (ord("s"),) or ord("0") <= key <= ord("4"):
            level = -1 if key == ord("s") else key - ord("0")
            labels[(clip, t)] = {"clip": clip, "t": t, "level": level,
                                 "labelled_at": dt.datetime.now().isoformat(timespec="seconds")}
            save(args.out, labels)
            i += 1

    for c in caps.values():
        c.release()
    cv2.destroyAllWindows()
    lv = [int(r["level"]) for r in labels.values()]
    counts = {f"L{k}": lv.count(k) for k in range(5)}
    print(f"\nSaved {len(labels)} labels to {args.out}  {counts}  unsure: {lv.count(-1)}")
    if i >= total:
        print("All frames labelled. Next: python evaluate_levels.py")


if __name__ == "__main__":
    main()
