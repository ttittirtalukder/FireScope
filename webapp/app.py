"""
FireScope Web Server
====================
Serves the FireScope project showcase website and interactive demo API.
Runs out of the box in Demo/Rule-Based mode using firescope_core.py,
and automatically upgrades to full YOLO + GBM inference when weights
(best.pt, yolov8n.pt, severity_gbm.joblib) and ultralytics are available.
"""
import base64
import io
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
from flask import Flask, Response, abort, jsonify, redirect, render_template, request, send_from_directory
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent          # FireScope/webapp
PROJECT_DIR = BASE_DIR.parent                        # FireScope (main project)
MODELS_DIR = BASE_DIR / "models"
# Incident reports written by demo_live.py (snapshots, clips, report.html).
INCIDENTS_DIR = Path(os.environ.get("FIRESCOPE_INCIDENTS", PROJECT_DIR / "outputs" / "incidents"))
# Incident snapshots can show people and rooms. If FIRESCOPE_PASSWORD is set,
# the /incidents pages ask for it (any username works).
INCIDENTS_PASSWORD = os.environ.get("FIRESCOPE_PASSWORD", "")

# Use the main project's firescope_core.py, so the website always runs the
# same (latest) code as demo_live.py. Falls back to a local copy if the
# webapp folder is deployed on its own.
sys.path.insert(0, str(PROJECT_DIR))
import firescope_core as fc  # noqa: E402

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB upload cap


def _find_asset(filename: str) -> Path | None:
    """Locate a model asset in webapp/models/, webapp/, FireScope/models/ or FireScope/."""
    for candidate in (MODELS_DIR / filename, BASE_DIR / filename,
                      PROJECT_DIR / "models" / filename, PROJECT_DIR / filename):
        if candidate.is_file():
            return candidate
    return None


class EngineManager:
    """Loads optional YOLO and GBM models and manages per-session trackers."""

    def __init__(self):
        self.lock = threading.Lock()
        self.fire_model = None
        self.coco_model = None
        self.classifier = None
        self.ultralytics_available = False
        self.fire_model_path = _find_asset("best.pt")
        self.coco_model_path = _find_asset("yolov8n.pt")
        self.classifier_path = _find_asset("severity_gbm.joblib")
        self.sessions: dict[str, dict] = {}
        self._load_models()

    def _load_models(self):
        if self.classifier_path is not None:
            try:
                import joblib
                self.classifier = joblib.load(self.classifier_path)
            except Exception as exc:
                print(f"[FireScope] Could not load classifier {self.classifier_path}: {exc}")

        try:
            from ultralytics import YOLO  # noqa: F401
            self.ultralytics_available = True
        except ImportError:
            self.ultralytics_available = False

        if self.ultralytics_available and self.fire_model_path is not None:
            try:
                from ultralytics import YOLO
                self.fire_model = YOLO(str(self.fire_model_path))
                coco_target = str(self.coco_model_path) if self.coco_model_path else "yolov8n.pt"
                self.coco_model = YOLO(coco_target)
            except Exception as exc:
                print(f"[FireScope] Could not load YOLO models: {exc}")
                self.fire_model = None
                self.coco_model = None

    @property
    def yolo_ready(self) -> bool:
        return self.fire_model is not None and self.coco_model is not None

    @property
    def classifier_ready(self) -> bool:
        return self.classifier is not None

    def get_session(self, session_id: str) -> dict:
        with self.lock:
            now = time.time()
            # Prune stale sessions (> 30 min idle) and cap count
            if len(self.sessions) > 64:
                stale = [k for k, v in self.sessions.items() if now - v["updated"] > 1800]
                for k in stale:
                    del self.sessions[k]
            if session_id not in self.sessions:
                self.sessions[session_id] = self._new_session(now)
            self.sessions[session_id]["updated"] = now
            return self.sessions[session_id]

    def reset_session(self, session_id: str):
        with self.lock:
            self.sessions[session_id] = self._new_session(time.time())

    def _new_session(self, now):
        s = {
            "tracker": fc.TemporalTracker(window_sec=5.0),
            "smoother": fc.Smoother(hold=15),
            "last_stove": None,
            "analyzer": None,
            "updated": now,
        }
        if self.yolo_ready:
            # Same detector logic as demo_live.py: fire/smoke ids read from the
            # model, person + oven + cat/dog (display only) from COCO.
            s["analyzer"] = fc.FrameAnalyzer(self.fire_model, self.coco_model, 5.0)
        return s


engine = EngineManager()

# Test-set results of models/best.pt (25 epochs, merged D-Fire + Home Fire +
# kitchen data, 5,657 test images). Update if you retrain.
DETECTOR_RESULTS = {
    "map50": 0.771, "map50_95": 0.447, "fire_ap50": 0.738, "smoke_ap50": 0.804,
    "inference_ms": 0.8, "train_images": 19992, "val_images": 3214, "test_images": 5657,
}


def _connected_boxes(mask: np.ndarray, min_pixels: int, scale_x: float, scale_y: float, conf_base: float, max_boxes: int = 4):
    """Lightweight grid-cell bounding box extractor for demo mode without OpenCV."""
    h, w = mask.shape
    boxes = []
    ys, _ = np.where(mask)
    if len(ys) < min_pixels:
        return boxes

    # Coarse grid clustering (fast, deterministic, pure NumPy)
    cell_h, cell_w = max(8, h // 12), max(8, w // 12)
    grid_r = (h + cell_h - 1) // cell_h
    grid_c = (w + cell_w - 1) // cell_w
    active = np.zeros((grid_r, grid_c), dtype=bool)
    density = np.zeros((grid_r, grid_c), dtype=float)

    for r in range(grid_r):
        y0, y1 = r * cell_h, min(h, (r + 1) * cell_h)
        for c in range(grid_c):
            x0, x1 = c * cell_w, min(w, (c + 1) * cell_w)
            frac = float(mask[y0:y1, x0:x1].mean())
            density[r, c] = frac
            if frac >= 0.14:
                active[r, c] = True

    seen = np.zeros_like(active, dtype=bool)
    for r in range(grid_r):
        for c in range(grid_c):
            if not active[r, c] or seen[r, c]:
                continue
            stack = [(r, c)]
            seen[r, c] = True
            comp = []
            while stack:
                cr, cc = stack.pop()
                comp.append((cr, cc))
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < grid_r and 0 <= nc < grid_c and active[nr, nc] and not seen[nr, nc]:
                            seen[nr, nc] = True
                            stack.append((nr, nc))
            min_r = min(p[0] for p in comp)
            max_r = max(p[0] for p in comp)
            min_c = min(p[1] for p in comp)
            max_c = max(p[1] for p in comp)
            y0, y1 = min_r * cell_h, min(h, (max_r + 1) * cell_h)
            x0, x1 = min_c * cell_w, min(w, (max_c + 1) * cell_w)
            sub = mask[y0:y1, x0:x1]
            sub_ys, sub_xs = np.where(sub)
            if len(sub_ys) < min_pixels:
                continue
            bx1 = float((x0 + int(sub_xs.min())) * scale_x)
            by1 = float((y0 + int(sub_ys.min())) * scale_y)
            bx2 = float((x0 + int(sub_xs.max()) + 1) * scale_x)
            by2 = float((y0 + int(sub_ys.max()) + 1) * scale_y)
            avg_d = float(np.mean([density[p[0], p[1]] for p in comp]))
            conf = min(0.97, conf_base + 0.35 * avg_d)
            boxes.append((bx1, by1, bx2, by2, round(conf, 3)))

    boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    return boxes[:max_boxes]


def heuristic_detect(rgb: np.ndarray):
    """
    Demo-mode color/luminance fire & smoke detector (pure NumPy + PIL).
    Used when best.pt / ultralytics is not installed so webcam and image/video
    uploads still produce realistic bounding boxes fed into firescope_core.py.
    """
    orig_h, orig_w = rgb.shape[:2]
    target_w = 240
    target_h = max(90, int(orig_h * (target_w / max(1, orig_w))))
    pil_small = Image.fromarray(rgb).resize((target_w, target_h), Image.BILINEAR)
    arr = np.asarray(pil_small, dtype=np.float32)

    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    sat = np.divide(max_c - min_c, max_c, out=np.zeros_like(max_c), where=max_c > 1)

    # Flame signature: bright, warm (R > G >= B), high saturation or intense hot core
    fire_mask = (
        ((r > 190) & (g > 75) & (r > g * 1.12) & (g > b * 1.15) & (sat > 0.35))
        | ((r > 240) & (g > 210) & (b < 185) & (sat > 0.22))
    )

    # Smoke signature: low-saturation mid/light gray haze not overlapping fire
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    smoke_mask = (
        (~fire_mask)
        & (sat < 0.14)
        & (lum > 115)
        & (lum < 215)
        & (np.abs(r - g) < 16)
        & (np.abs(g - b) < 16)
    )
    # Require smoke to be plausible only when fire is present or in upper 70%
    if not np.any(fire_mask):
        smoke_mask[:] = False

    scale_x = orig_w / float(target_w)
    scale_y = orig_h / float(target_h)
    min_px = max(18, int(target_w * target_h * 0.0012))

    fire_boxes = _connected_boxes(fire_mask, min_px, scale_x, scale_y, conf_base=0.58)
    smoke_boxes = _connected_boxes(smoke_mask, min_px * 2, scale_x, scale_y, conf_base=0.45)
    return fire_boxes, smoke_boxes


def _classify_and_format(feats: dict, boxes: dict, session: dict, use_smoother: bool = True):
    """Run severity classification (GBM if present, else rule_severity) and smoothing."""
    proba_list = None
    if engine.classifier_ready:
        vec = np.array([[feats[k] for k in fc.ALL_FEATURES]])
        proba = engine.classifier.predict_proba(vec)[0]
        raw = int(engine.classifier.classes_[int(np.argmax(proba))])
        score = fc.score_from_proba(proba, engine.classifier.classes_)
        proba_list = [round(float(p), 4) for p in proba]
    else:
        raw = fc.rule_severity(feats)
        score = fc.score_from_level(raw)

    level = session["smoother"].update(raw) if use_smoother else raw
    if level > raw:
        score = max(score, fc.score_from_level(level) - 1.0)

    return {
        "features": {k: round(float(v), 5) for k, v in feats.items()},
        "boxes": boxes,
        "raw_level": int(raw),
        "level": int(level),
        "level_name": fc.LEVEL_NAMES[level],
        "action": fc.ACTIONS[level],
        "score": round(float(score), 2),
        "probabilities": proba_list,
    }


def _decode_image_from_request() -> np.ndarray:
    if "file" in request.files:
        raw_bytes = request.files["file"].read()
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        return np.asarray(img)
    data = request.get_json(silent=True) or {}
    b64 = data.get("image", "")
    if "," in b64:
        b64 = b64.split(",", 1)[1]
    raw_bytes = base64.b64decode(b64)
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    return np.asarray(img)


@app.route("/")
def index():
    return render_template("index.html")


def _incidents_auth_ok():
    if not INCIDENTS_PASSWORD:
        return True
    auth = request.authorization
    return auth is not None and auth.password == INCIDENTS_PASSWORD


@app.route("/incidents")
@app.route("/incidents/")
def incidents_home():
    return redirect("/incidents/report.html")


@app.route("/incidents/<path:filename>")
def incidents_files(filename):
    """Serve report.html, all_incidents.html, snapshots and clips.
    send_from_directory refuses paths outside INCIDENTS_DIR."""
    if not _incidents_auth_ok():
        return Response("FireScope incident reports: password required.", 401,
                        {"WWW-Authenticate": 'Basic realm="FireScope incidents"'})
    if not (INCIDENTS_DIR / "report.html").exists():
        return ("<h2>No incident report yet.</h2><p>Run <code>python demo_live.py</code> "
                "from the FireScope folder; incidents appear here afterwards.</p>"
                "<p><a href='/'>&larr; Back to FireScope</a></p>"), 404
    if filename.lower().endswith(".csv"):
        abort(404)   # keep the raw log private; the pages show everything needed
    return send_from_directory(INCIDENTS_DIR, filename)


@app.route("/api/incidents", methods=["GET"])
def api_incidents():
    """Latest incidents as JSON (for the home page card)."""
    import csv
    if not _incidents_auth_ok():
        return jsonify({"locked": True, "incidents": []})
    path = INCIDENTS_DIR / "incidents.csv"
    rows = []
    if path.exists():
        with open(path) as f:
            rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: r["wall_start"], reverse=True)
    keep = ("incident_id", "wall_start", "duration_sec", "peak_level", "peak_level_name",
            "peak_score", "recommended_action", "peak_snapshot")
    return jsonify({"locked": False, "total": len(rows),
                    "incidents": [{k: r.get(k, "") for k in keep} for r in rows[:5]]})


@app.route("/api/status", methods=["GET"])
def api_status():
    return jsonify({
        "mode": "yolo" if engine.yolo_ready else "demo",
        "yolo_ready": engine.yolo_ready,
        "ultralytics_available": engine.ultralytics_available,
        "fire_model_found": engine.fire_model_path is not None,
        "classifier_ready": engine.classifier_ready,
        "level_names": fc.LEVEL_NAMES,
        "actions": fc.ACTIONS,
        "thresholds": fc.TH,
        "frame_features": fc.FRAME_FEATURES,
        "temporal_features": fc.TEMPORAL_FEATURES,
        "detector_results": DETECTOR_RESULTS,
        "incidents_available": (INCIDENTS_DIR / "report.html").exists(),
        "incidents_protected": bool(INCIDENTS_PASSWORD),
    })


@app.route("/api/reset", methods=["POST"])
def api_reset():
    data = request.get_json(silent=True) or {}
    session_id = str(data.get("session_id", "default"))
    engine.reset_session(session_id)
    return jsonify({"ok": True, "session_id": session_id})


@app.route("/api/analyze_frame", methods=["POST"])
def api_analyze_frame():
    try:
        rgb = _decode_image_from_request()
    except Exception as exc:
        return jsonify({"error": f"Invalid image payload: {exc}"}), 400

    data = request.get_json(silent=True) or {}
    if not data and request.form:
        data = request.form.to_dict()

    session_id = str(data.get("session_id", "default"))
    t = float(data.get("t", time.time()))
    use_smoother = str(data.get("smooth", "true")).lower() != "false"
    person_override = data.get("person_override", None)
    stove_roi = data.get("stove_roi", None)
    if isinstance(stove_roi, list) and len(stove_roi) == 4:
        stove_roi = tuple(float(v) for v in stove_roi)
    else:
        stove_roi = None

    h, w = rgb.shape[:2]
    session = engine.get_session(session_id)

    if engine.yolo_ready:
        analyzer = session["analyzer"]
        analyzer.stove_roi = stove_roi
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        feats, boxes = analyzer.analyze(bgr, t)
        result = _classify_and_format(feats, boxes, session, use_smoother=use_smoother)
        result["mode"] = "yolo"
        result["frame_size"] = {"w": w, "h": h}
        return jsonify(result)
    else:
        fire, smoke = heuristic_detect(rgb)
        if stove_roi is None:
            # Default centered kitchen stove ROI for demo webcam/upload mode
            stove = (round(w * 0.25, 1), round(h * 0.45, 1), round(w * 0.75, 1), round(h * 0.92, 1))
        else:
            stove = stove_roi
        if person_override is True or str(person_override).lower() == "true":
            person = [(round(w * 0.06, 1), round(h * 0.18, 1), round(w * 0.28, 1), round(h * 0.92, 1), 0.91)]
        else:
            person = []
        inference_mode = "demo_heuristic"

    feats = fc.frame_features(fire, smoke, person, stove, w, h)
    feats.update(session["tracker"].update(t, feats))
    boxes = {"fire": fire, "smoke": smoke, "person": person, "stove": stove, "animal": []}

    result = _classify_and_format(feats, boxes, session, use_smoother=use_smoother)
    result["mode"] = inference_mode
    result["frame_size"] = {"w": w, "h": h}
    return jsonify(result)


@app.route("/api/simulate_step", methods=["POST"])
def api_simulate_step():
    """Evaluate a synthetic scene frame through real firescope_core.py logic."""
    data = request.get_json(silent=True) or {}
    session_id = str(data.get("session_id", "sim"))
    t = float(data.get("t", 0.0))
    w = int(data.get("frame_w", 640))
    h = int(data.get("frame_h", 360))
    fire = [tuple(map(float, b)) for b in data.get("fire", [])]
    smoke = [tuple(map(float, b)) for b in data.get("smoke", [])]
    person = [tuple(map(float, b)) for b in data.get("person", [])]
    stove = tuple(map(float, data["stove"])) if data.get("stove") else None

    session = engine.get_session(session_id)
    feats = fc.frame_features(fire, smoke, person, stove, w, h)
    feats.update(session["tracker"].update(t, feats))
    boxes = {"fire": fire, "smoke": smoke, "person": person, "stove": stove}

    result = _classify_and_format(feats, boxes, session, use_smoother=True)
    result["mode"] = "classifier" if engine.classifier_ready else "rule_based"
    return jsonify(result)


@app.route("/api/evaluate_features", methods=["POST"])
def api_evaluate_features():
    """Evaluate user-adjusted feature sliders directly with firescope_core.py."""
    data = request.get_json(silent=True) or {}
    feats = {
        "flame_area": float(data.get("flame_area", 0.0)),
        "smoke_area": float(data.get("smoke_area", 0.0)),
        "stove_overlap": float(data.get("stove_overlap", 0.0)),
        "person": int(bool(data.get("person", 0))),
        "fire_conf": float(data.get("fire_conf", 0.85)),
        "growth": float(data.get("growth", 0.0)),
        "flicker": float(data.get("flicker", 0.1)),
        "smoke_trend": float(data.get("smoke_trend", 0.0)),
        "unattended_sec": float(data.get("unattended_sec", 0.0)),
        "fire_persist": float(data.get("fire_persist", 1.0 if float(data.get("flame_area", 0.0)) > 0 else 0.0)),
    }

    proba_list = None
    if engine.classifier_ready:
        vec = np.array([[feats[k] for k in fc.ALL_FEATURES]])
        proba = engine.classifier.predict_proba(vec)[0]
        level = int(engine.classifier.classes_[int(np.argmax(proba))])
        score = fc.score_from_proba(proba, engine.classifier.classes_)
        proba_list = [round(float(p), 4) for p in proba]
        model_used = "severity_gbm.joblib"
    else:
        level = fc.rule_severity(feats)
        score = fc.score_from_level(level)
        model_used = "rule_severity"

    return jsonify({
        "features": feats,
        "level": int(level),
        "level_name": fc.LEVEL_NAMES[level],
        "action": fc.ACTIONS[level],
        "score": round(float(score), 2),
        "probabilities": proba_list,
        "model_used": model_used,
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5001))
    report = INCIDENTS_DIR / "report.html"
    print(f"[FireScope] Incident reports folder: {INCIDENTS_DIR}")
    print(f"[FireScope] report.html {'found' if report.exists() else 'NOT found yet (run demo_live.py first)'}")
    print(f"[FireScope] Open http://localhost:{port}/incidents to see the fire log")
    app.run(host="0.0.0.0", port=port, debug=False)
