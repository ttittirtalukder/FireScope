"""
FireScope core: per-frame features, temporal features, severity rules,
severity classifier and evaluation metrics.

Used by both the Colab notebook (training / evaluation) and demo_live.py
(live webcam demo). Every threshold below is a STARTING value: tune it on
your validation clips and report the final values in your paper.
"""
from collections import deque

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Class ids
# ----------------------------------------------------------------------------
# Fine-tuned fire model (D-Fire convention: 0 = smoke, 1 = fire).
# CHECK this against your data.yaml before trusting any result.
FIRE_MODEL_CLASSES = {0: "smoke", 1: "fire"}

# Pretrained COCO model (yolov8n.pt) gives us person and oven for free.
COCO_PERSON = 0
COCO_STOVE_LIKE = {69}          # 69 = oven. Add 68 (microwave) if useful.
COCO_ANIMALS = {15, 16}         # cat, dog: detected for display only (purple boxes)

CONF_FIRE = 0.35
CONF_SMOKE = 0.35
CONF_PERSON = 0.40
CONF_STOVE = 0.30
CONF_ANIMAL = 0.40
# Safety first: fire on or near an animal is treated exactly like any other
# fire. Animals are only drawn on screen; they never suppress a detection.

LEVEL_NAMES = {
    0: "L0 No fire / controlled flame",
    1: "L1 Small fire, attended",
    2: "L2 Unattended or growing",
    3: "L3 Spreading in room",
    4: "L4 Room involvement",
}
ACTIONS = {
    0: "No action",
    1: "Keep watching",
    2: "Alert occupant - extinguish (lid / Class K for oil)",
    3: "Evacuate - CALL FIRE DEPARTMENT",
    4: "EMERGENCY - CALL FIRE DEPARTMENT NOW",
}

FRAME_FEATURES = ["flame_area", "smoke_area", "stove_overlap", "person", "fire_conf"]
TEMPORAL_FEATURES = ["growth", "flicker", "smoke_trend", "unattended_sec", "fire_persist"]
ALL_FEATURES = FRAME_FEATURES + TEMPORAL_FEATURES


# ----------------------------------------------------------------------------
# Geometry helpers
# ----------------------------------------------------------------------------
def box_area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def box_intersection(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def boxes_from_result(result, wanted_classes, conf_min):
    """Return [(x1, y1, x2, y2, conf), ...] for the wanted classes of one
    Ultralytics result."""
    out = []
    if result is None or result.boxes is None or len(result.boxes) == 0:
        return out
    xyxy = result.boxes.xyxy.cpu().numpy()
    cls = result.boxes.cls.cpu().numpy().astype(int)
    conf = result.boxes.conf.cpu().numpy()
    for b, c, p in zip(xyxy, cls, conf):
        if c in wanted_classes and p >= conf_min:
            out.append((float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(p)))
    return out


# ----------------------------------------------------------------------------
# Per-frame features (paper Eq. 3-4)
# ----------------------------------------------------------------------------
def frame_features(fire_boxes, smoke_boxes, person_boxes, stove_box, frame_w, frame_h):
    """fire_boxes etc. are lists of (x1, y1, x2, y2, conf).
    stove_box is (x1, y1, x2, y2) or None."""
    A = float(frame_w * frame_h)
    fire_area = sum(box_area(b) for b in fire_boxes)
    smoke_area = sum(box_area(b) for b in smoke_boxes)

    if fire_area > 0 and stove_box is not None:
        inter = sum(box_intersection(b, stove_box) for b in fire_boxes)
        overlap = min(1.0, inter / fire_area)
    else:
        overlap = 0.0

    return {
        "flame_area": min(1.0, fire_area / A),          # a_t
        "smoke_area": min(1.0, smoke_area / A),
        "stove_overlap": overlap,                         # o_t
        "person": 1 if person_boxes else 0,               # p_t
        "fire_conf": max((b[4] for b in fire_boxes), default=0.0),
    }


# ----------------------------------------------------------------------------
# Temporal features over a sliding window (paper Eq. 5-7)
# ----------------------------------------------------------------------------
class TemporalTracker:
    """Keeps the last `window_sec` seconds of frame features and computes
    growth, flicker, smoke trend, unattended time and fire persistence."""

    def __init__(self, window_sec=5.0, persist_sec=2.0):
        self.window_sec = window_sec
        self.persist_sec = persist_sec
        self.buf = deque()              # (t, features)
        self.last_person_t = None
        self.fire_start_t = None

    def _persistence(self, ts, a):
        """Share of the last `persist_sec` seconds in which fire was visible.
        Measured against the full period (not just the frames seen so far),
        so one early frame cannot count as 100%."""
        t_now = ts[-1]
        fire_time = 0.0
        for i in range(1, len(ts)):
            if ts[i] > t_now - self.persist_sec and a[i] > 0:
                fire_time += ts[i] - max(ts[i - 1], t_now - self.persist_sec)
        return float(min(1.0, fire_time / self.persist_sec))

    def update(self, t, feats):
        self.buf.append((t, feats))
        while self.buf and t - self.buf[0][0] > self.window_sec:
            self.buf.popleft()

        fire_now = feats["flame_area"] > 0
        if feats["person"]:
            self.last_person_t = t
        if fire_now and self.fire_start_t is None:
            self.fire_start_t = t
        if not fire_now and feats["smoke_area"] == 0:
            self.fire_start_t = None

        ts = np.array([x[0] for x in self.buf])
        a = np.array([x[1]["flame_area"] for x in self.buf])
        s = np.array([x[1]["smoke_area"] for x in self.buf])
        dt = max(ts[-1] - ts[0], 1e-6)

        n = len(a)
        # Only trust growth once the window covers at least half its length;
        # over a fraction of a second, normal noise looks like fast growth.
        if n >= 3 and dt >= 0.5 * self.window_sec:
            k = max(1, n // 3)
            growth = (a[-k:].mean() - a[:k].mean()) / dt          # g_t
            smoke_trend = (s[-k:].mean() - s[:k].mean()) / dt
        else:
            growth = smoke_trend = 0.0

        flicker = float(a.std() / a.mean()) if a.mean() > 1e-4 else 0.0   # phi_t

        if self.fire_start_t is not None:
            since = self.last_person_t if self.last_person_t is not None else self.fire_start_t
            unattended = 0.0 if feats["person"] else t - max(since, self.fire_start_t)  # u_t
        else:
            unattended = 0.0

        return {
            "growth": float(growth),
            "flicker": float(flicker),
            "smoke_trend": float(smoke_trend),
            "unattended_sec": float(max(0.0, unattended)),
            "fire_persist": self._persistence(ts, a),
        }


# ----------------------------------------------------------------------------
# Rule-based severity (used before the classifier is trained, and as a
# baseline in your evaluation)
# ----------------------------------------------------------------------------
TH = dict(
    min_flame=0.001,        # below this = no fire
    small_flame=0.03,       # a cooking-size flame
    room_flame=0.20,        # large part of the view burning
    spread_flame=0.08,      # clearly bigger than a pan
    heavy_smoke=0.25,
    on_stove=0.7,           # most of the flame overlaps the stove/oven box
    fast_growth=0.01,       # flame-area fraction per second
    unattended_long=60.0,   # seconds
    min_persist=0.6,        # fire must be visible >= 60% of the last 2 s (rejects brief look-alikes)
)


def rule_severity(f):
    """f = dict with ALL_FEATURES. Returns level 0-4."""
    a, s = f["flame_area"], f["smoke_area"]
    # Brief detections (a passing orange object) are not treated as fire.
    if f.get("fire_persist", 1.0) < TH["min_persist"] and s < TH["heavy_smoke"]:
        return 0
    if a < TH["min_flame"] and s < 0.02:
        return 0
    if a >= TH["room_flame"]:
        return 4
    if a >= TH["spread_flame"] or s >= TH["heavy_smoke"] or (
        a >= TH["small_flame"] and f["stove_overlap"] < 0.3
    ):
        return 3
    controlled = (
        f["stove_overlap"] >= TH["on_stove"]
        and a < TH["small_flame"]
        and f["growth"] < TH["fast_growth"]
    )
    if controlled:
        if f["person"] or f["unattended_sec"] < TH["unattended_long"]:
            return 0
        return 1
    level = 1 if f["person"] else 2
    if f["growth"] >= TH["fast_growth"] or f["unattended_sec"] >= TH["unattended_long"]:
        level += 1
    return min(level, 3)


def score_from_level(level):
    return 2.5 * level


def score_from_proba(proba, classes):
    """Paper Eq. 8: S_t = 2.5 * sum_k k * P(k)."""
    return 2.5 * float(np.dot(proba, np.asarray(classes, dtype=float)))


class Smoother:
    """Escalate immediately, de-escalate only after `hold` calm frames,
    so the alert does not flicker on and off."""

    def __init__(self, hold=15):
        self.hold, self.level, self.calm = hold, 0, 0

    def update(self, level):
        if level >= self.level:
            self.level, self.calm = level, 0
        else:
            self.calm += 1
            if self.calm >= self.hold:
                self.level, self.calm = level, 0
        return self.level


# ----------------------------------------------------------------------------
# Running the two detectors on one frame
# ----------------------------------------------------------------------------
class FrameAnalyzer:
    def __init__(self, fire_model, coco_model, window_sec=5.0, stove_roi=None, imgsz=640, conf_fire=None):
        """imgsz: size the fire model looks at. 640 = trained size (fast); 1280 finds small,
        early flames in wide or 360-degree views better, at about 3-4x the cost.
        conf_fire: confidence needed for fire/smoke (default CONF_FIRE / CONF_SMOKE)."""
        self.imgsz = imgsz
        self.conf_fire = conf_fire
        """stove_roi: optional fixed (x1, y1, x2, y2) of the stove in the
        camera view. Strongly recommended for a fixed kitchen camera; when
        None, the last detected COCO oven box is used."""
        self.fire_model = fire_model
        self.coco_model = coco_model
        # Read class ids from the trained model itself, so a dataset that
        # orders them differently (e.g. 0 = fire, 1 = smoke) still works.
        names = getattr(fire_model, "names", None) or FIRE_MODEL_CLASSES
        self.fire_ids = {k for k, v in names.items() if "fire" in str(v).lower()}
        self.smoke_ids = {k for k, v in names.items() if "smoke" in str(v).lower()}
        self.tracker = TemporalTracker(window_sec)
        self.stove_roi = stove_roi
        self.last_stove = None

    def analyze(self, frame, t):
        h, w = frame.shape[:2]
        fr = self.fire_model.predict(frame, verbose=False, imgsz=self.imgsz)[0]
        cr = self.coco_model.predict(frame, verbose=False, classes=[COCO_PERSON, *COCO_STOVE_LIKE, *COCO_ANIMALS])[0]

        fire = boxes_from_result(fr, self.fire_ids, self.conf_fire or CONF_FIRE)
        smoke = boxes_from_result(fr, self.smoke_ids, self.conf_fire or CONF_SMOKE)
        person = boxes_from_result(cr, {COCO_PERSON}, CONF_PERSON)
        stoves = boxes_from_result(cr, COCO_STOVE_LIKE, CONF_STOVE)
        animals = boxes_from_result(cr, COCO_ANIMALS, CONF_ANIMAL)   # display only
        if stoves:
            self.last_stove = max(stoves, key=lambda b: b[4])[:4]
        stove = self.stove_roi or self.last_stove

        feats = frame_features(fire, smoke, person, stove, w, h)
        feats.update(self.tracker.update(t, feats))
        boxes = {"fire": fire, "smoke": smoke, "person": person, "stove": stove, "animal": animals}
        return feats, boxes


def process_video(path, fire_model, coco_model, every_n=2, window_sec=5.0, stove_roi=None):
    """Run the pipeline on a video file. Returns one row per processed frame."""
    import cv2

    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    analyzer = FrameAnalyzer(fire_model, coco_model, window_sec, stove_roi)
    rows, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % every_n == 0:
            t = i / fps
            feats, _ = analyzer.analyze(frame, t)
            feats["t"] = t
            feats["rule_level"] = rule_severity(feats)
            rows.append(feats)
        i += 1
    cap.release()
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Labels, training and evaluation
# ----------------------------------------------------------------------------
def attach_labels(features_df, labels_df):
    """features_df needs columns clip, t. labels_df has clip, start_sec,
    end_sec, level (one row per labelled segment). Unlabelled frames are
    dropped."""
    out = []
    for clip, g in features_df.groupby("clip"):
        segs = labels_df[labels_df["clip"] == clip]
        g = g.copy()
        g["level"] = np.nan
        for _, s in segs.iterrows():
            m = (g["t"] >= s["start_sec"]) & (g["t"] < s["end_sec"])
            g.loc[m, "level"] = s["level"]
        out.append(g)
    df = pd.concat(out, ignore_index=True) if out else features_df.iloc[0:0]
    df = df.dropna(subset=["level"])
    df["level"] = df["level"].astype(int)
    return df


def cost_weights(y, alpha=3.0):
    """Cost-sensitive sample weights (paper Eq. 1-2): higher levels weigh
    more, so under-rating an emergency costs the model more."""
    y = np.asarray(y)
    return 1.0 + alpha * y / 4.0


def train_severity(df, features=ALL_FEATURES, alpha=3.0, seed=0):
    from sklearn.ensemble import GradientBoostingClassifier

    clf = GradientBoostingClassifier(random_state=seed)
    clf.fit(df[features].values, df["level"].values, sample_weight=cost_weights(df["level"], alpha))
    return clf


def evaluate(y_true, y_pred):
    from sklearn.metrics import accuracy_score, confusion_matrix

    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    emerg = y_true >= 3
    normal = y_true <= 1
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "mean_abs_level_error": float(np.mean(np.abs(y_true - y_pred))),
        "missed_emergency_rate": float(np.mean(y_pred[emerg] <= 1)) if emerg.any() else float("nan"),
        "false_alarm_rate": float(np.mean(y_pred[normal] >= 2)) if normal.any() else float("nan"),
        "n_frames": int(len(y_true)),
        "confusion": confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3, 4]),
    }
