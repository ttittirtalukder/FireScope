"""
Incident logging, reporting and fire zoom for FireScope.

IncidentLogger turns the per-frame severity stream into discrete fire
incidents. For each incident it saves:
    first.jpg   annotated frame when the incident started
    peak.jpg    annotated frame at the highest severity
    clip.mp4    annotated video, including a few seconds BEFORE detection
and appends one row to incidents.csv (every incident is kept there). At the
end it writes two pages:
    report.html         the 5 most recent incidents, with a link to the rest
    all_incidents.html  every incident ever recorded

An incident starts when the (smoothed) level reaches `start_level` and ends
after the level has stayed below it for `end_calm_sec` seconds.
"""
import csv
import html
import os
from collections import deque
from datetime import datetime, timedelta

import cv2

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
CSV_FIELDS = [
    "incident_id", "source", "wall_start", "wall_end", "video_start_sec", "video_end_sec",
    "duration_sec", "peak_level", "peak_level_name", "peak_score", "recommended_action",
    "time_to_peak_sec", "max_flame_area", "max_smoke_area", "person_seen",
    "max_unattended_sec", "first_snapshot", "peak_snapshot", "clip",
]


# ----------------------------------------------------------------------------
# Zoom inset
# ----------------------------------------------------------------------------
def draw_zoom(annotated, clean, fire_boxes, smoke_boxes=(), scale=0.33, pad=0.5, top=80,
              max_area=0.12):
    """Draw a close-up of the fire region in a top corner of `annotated`,
    on the side away from the fire. Crops from `clean` (the frame before
    any drawing). Uses the union of fire boxes; falls back to smoke boxes.
    Skipped when the fire already fills more than `max_area` of the view
    (a big fire needs no zoom)."""
    boxes = list(fire_boxes) or list(smoke_boxes)
    if not boxes:
        return
    h, w = clean.shape[:2]
    x1 = min(b[0] for b in boxes); y1 = min(b[1] for b in boxes)
    x2 = max(b[2] for b in boxes); y2 = max(b[3] for b in boxes)
    bw, bh = x2 - x1, y2 - y1
    if bw * bh > max_area * w * h:
        return
    side = max(bw, bh) * (1 + 2 * pad)          # square crop with padding
    side = max(side, 0.08 * max(w, h))          # never zoom in absurdly far
    side = min(side, w, h)                      # keep the crop square and inside the frame
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    cx1 = int(max(0, min(w - side, cx - side / 2))); cy1 = int(max(0, min(h - side, cy - side / 2)))
    cx2 = int(min(w, cx1 + side)); cy2 = int(min(h, cy1 + side))
    crop = clean[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return

    out = int(min(w, h) * scale * 1.6)
    out = max(120, min(out, w // 2, h - top - 10))
    zoom = cv2.resize(crop, (out, out), interpolation=cv2.INTER_CUBIC)
    if cx > w / 2:                              # fire on the right -> inset on the left
        zx1 = 10
        zx2 = zx1 + out
    else:
        zx2 = w - 10
        zx1 = zx2 - out
    zy1 = top + 22
    zy2 = zy1 + out
    if zy2 > h:
        return
    annotated[zy1:zy2, zx1:zx2] = zoom
    cv2.rectangle(annotated, (zx1 - 2, zy1 - 2), (zx2 + 2, zy2 + 2), (0, 0, 255), 2)
    label = "ZOOM: fire" if fire_boxes else "ZOOM: smoke"
    cv2.rectangle(annotated, (zx1 - 2, zy1 - 22), (zx1 + 110, zy1 - 2), (0, 0, 255), -1)
    cv2.putText(annotated, label, (zx1 + 4, zy1 - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


def open_writer(path, fps, size):
    """H.264 ("avc1") plays inside web browsers; fall back to mp4v if this
    OpenCV build has no H.264 encoder (the clip then downloads instead)."""
    for code in ("avc1", "mp4v"):
        w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*code), fps, size)
        if w.isOpened():
            return w
        w.release()
    raise RuntimeError(f"Could not open a video writer for {path}")


# ----------------------------------------------------------------------------
# Incident logger
# ----------------------------------------------------------------------------
class IncidentLogger:
    def __init__(self, out_dir, source_name, start_level=1, end_calm_sec=10.0,
                 min_duration_sec=2.0, preroll_sec=3.0, fps_hint=15.0, wall_start=None):
        self.root = out_dir
        os.makedirs(self.root, exist_ok=True)
        self.source = source_name
        self.start_level = start_level
        self.end_calm_sec = end_calm_sec
        self.min_duration_sec = min_duration_sec
        self.fps = fps_hint
        self.preroll = deque(maxlen=max(1, int(preroll_sec * fps_hint)))
        self.wall_start = wall_start or datetime.now()
        self.csv_path = os.path.join(self.root, "incidents.csv")
        self.active = None
        self.records = []
        self.counter = self._next_id()

    def _next_id(self):
        n = 0
        if os.path.exists(self.csv_path):
            with open(self.csv_path) as f:
                n = sum(1 for _ in csv.DictReader(f))
        return n

    def _wall(self, t):
        return (self.wall_start + timedelta(seconds=t)).strftime("%Y-%m-%d %H:%M:%S")

    # -- main entry point, call once per processed frame --
    def update(self, t, level, score, feats, annotated):
        """t = seconds since the stream started (video time for files)."""
        if self.active is None:
            self.preroll.append(annotated.copy())
            if level >= self.start_level:
                self._start(t, level, score, feats, annotated)
            return None

        a = self.active
        a["writer"].write(annotated)
        a["last_t"] = t
        a["max_flame"] = max(a["max_flame"], feats.get("flame_area", 0.0))
        a["max_smoke"] = max(a["max_smoke"], feats.get("smoke_area", 0.0))
        a["max_unattended"] = max(a["max_unattended"], feats.get("unattended_sec", 0.0))
        a["person_seen"] = a["person_seen"] or bool(feats.get("person", 0))
        if level > a["peak_level"] or (level == a["peak_level"] and score > a["peak_score"]):
            a.update(peak_level=level, peak_score=score, peak_t=t)
            cv2.imwrite(a["peak_path"], annotated)

        if level >= self.start_level:
            a["calm_since"] = None
        else:
            if a["calm_since"] is None:
                a["calm_since"] = t
            if t - a["calm_since"] >= self.end_calm_sec:
                return self._close(end_t=a["calm_since"])
        return None

    def _start(self, t, level, score, feats, annotated):
        self.counter += 1
        iid = f"incident_{self.counter:03d}"
        folder = os.path.join(self.root, iid)
        os.makedirs(folder, exist_ok=True)
        h, w = annotated.shape[:2]
        clip = os.path.join(folder, "clip.mp4")
        writer = open_writer(clip, self.fps, (w, h))
        for f in self.preroll:                       # seconds before detection
            writer.write(f)
        writer.write(annotated)
        first = os.path.join(folder, "first.jpg")
        cv2.imwrite(first, annotated)
        peak = os.path.join(folder, "peak.jpg")
        cv2.imwrite(peak, annotated)
        self.active = dict(
            id=iid, folder=folder, writer=writer, start_t=t, last_t=t, calm_since=None,
            peak_level=level, peak_score=score, peak_t=t,
            max_flame=feats.get("flame_area", 0.0), max_smoke=feats.get("smoke_area", 0.0),
            max_unattended=feats.get("unattended_sec", 0.0), person_seen=bool(feats.get("person", 0)),
            first_path=first, peak_path=peak, clip_path=clip,
        )
        print(f"[incident] {iid} STARTED at {self._wall(t)} ({LEVEL_NAMES[level]})")

    def _close(self, end_t=None):
        a = self.active
        self.active = None
        a["writer"].release()
        end_t = a["last_t"] if end_t is None else end_t
        duration = end_t - a["start_t"]
        if duration < self.min_duration_sec and a["peak_level"] < 3:
            # a blip, not an incident: discard its files
            for p in (a["first_path"], a["peak_path"], a["clip_path"]):
                if os.path.exists(p):
                    os.remove(p)
            try:
                os.rmdir(a["folder"])
            except OSError:
                pass
            self.counter -= 1
            print(f"[incident] {a['id']} discarded (only {duration:.1f}s)")
            self.preroll.clear()
            return None

        rel = lambda p: os.path.relpath(p, self.root)
        row = {
            "incident_id": a["id"], "source": self.source,
            "wall_start": self._wall(a["start_t"]), "wall_end": self._wall(end_t),
            "video_start_sec": round(a["start_t"], 1), "video_end_sec": round(end_t, 1),
            "duration_sec": round(duration, 1),
            "peak_level": a["peak_level"], "peak_level_name": LEVEL_NAMES[a["peak_level"]],
            "peak_score": round(a["peak_score"], 1), "recommended_action": ACTIONS[a["peak_level"]],
            "time_to_peak_sec": round(a["peak_t"] - a["start_t"], 1),
            "max_flame_area": round(a["max_flame"], 4), "max_smoke_area": round(a["max_smoke"], 4),
            "person_seen": "yes" if a["person_seen"] else "no",
            "max_unattended_sec": round(a["max_unattended"], 1),
            "first_snapshot": rel(a["first_path"]), "peak_snapshot": rel(a["peak_path"]),
            "clip": rel(a["clip_path"]),
        }
        new = not os.path.exists(self.csv_path)
        with open(self.csv_path, "a", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            if new:
                wr.writeheader()
            wr.writerow(row)
        self.records.append(row)
        print(f"[incident] {a['id']} ENDED: {duration:.0f}s, peak {LEVEL_NAMES[a['peak_level']]}")
        self.preroll.clear()
        return row

    def finish(self):
        """Close any open incident and write report.html. Returns its path."""
        if self.active is not None:
            self._close()
        return write_report(self.root)


# ----------------------------------------------------------------------------
# HTML report (reads incidents.csv, so it includes earlier sessions too)
# ----------------------------------------------------------------------------
LEVEL_COLORS = {0: "#4caf50", 1: "#e0c200", 2: "#ff9800", 3: "#ff5722", 4: "#d50000"}


def write_report(root, recent=5):
    """Write report.html (latest `recent` incidents) and all_incidents.html
    (all of them). Returns the path of report.html."""
    csv_path = os.path.join(root, "incidents.csv")
    rows = []
    if os.path.exists(csv_path):
        with open(csv_path) as f:
            rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: r["wall_start"], reverse=True)

    total = len(rows)
    older = total - recent
    if older > 0:
        note = (f'<p class="more">Showing the {recent} most recent of {total} incidents. '
                f'<a href="all_incidents.html">See all {total} incidents &rarr;</a></p>')
    else:
        note = ""
    back = '<p class="more"><a href="report.html">&larr; Back to recent incidents</a></p>'
    _write_page(os.path.join(root, "all_incidents.html"), rows, rows, "FireScope: All Incidents", back)
    return _write_page(os.path.join(root, "report.html"), rows, rows[:recent], "FireScope Incident Report", note)


def _write_page(out, all_rows, rows, title, note):
    def e(x):
        return html.escape(str(x))

    cards = []
    for r in rows:
        lvl = int(r["peak_level"])
        cards.append(f"""
<section class="card" style="border-left-color:{LEVEL_COLORS[lvl]}">
  <div class="head">
    <h2>{e(r['incident_id'])}</h2>
    <span class="badge" style="background:{LEVEL_COLORS[lvl]}">{e(r['peak_level_name'])} &middot; {e(r['peak_score'])}/10</span>
  </div>
  <p class="action">Recommended action: <b>{e(r['recommended_action'])}</b></p>
  <table>
    <tr><th>Source</th><td>{e(r['source'])}</td><th>Duration</th><td>{e(r['duration_sec'])} s</td></tr>
    <tr><th>Started</th><td>{e(r['wall_start'])}</td><th>Ended</th><td>{e(r['wall_end'])}</td></tr>
    <tr><th>Video time</th><td>{e(r['video_start_sec'])}&ndash;{e(r['video_end_sec'])} s</td><th>Time to peak</th><td>{e(r['time_to_peak_sec'])} s</td></tr>
    <tr><th>Max flame area</th><td>{float(r['max_flame_area']):.1%} of view</td><th>Max smoke area</th><td>{float(r['max_smoke_area']):.1%} of view</td></tr>
    <tr><th>Person seen</th><td>{e(r['person_seen'])}</td><th>Longest unattended</th><td>{e(r['max_unattended_sec'])} s</td></tr>
  </table>
  <div class="shots">
    <figure><img src="{e(r['first_snapshot'])}" alt="first detection"><figcaption>First detection</figcaption></figure>
    <figure><img src="{e(r['peak_snapshot'])}" alt="peak severity"><figcaption>Peak severity</figcaption></figure>
  </div>
  <p><a href="{e(r['clip'])}">Open video clip</a></p>
</section>""")

    worst = max((int(r["peak_level"]) for r in all_rows), default=0)
    body = "\n".join(cards) if cards else "<p>No incidents recorded.</p>"
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>
body{{font-family:-apple-system,Segoe UI,Arial,sans-serif;background:#1b1714;color:#eee;margin:0;padding:24px}}
.wrap{{max-width:980px;margin:auto}} h1{{margin:0 0 4px}} .sub{{color:#aaa;margin-bottom:20px}}
.summary{{display:flex;gap:12px;margin-bottom:20px;flex-wrap:wrap}}
.stat{{background:#26201c;border-radius:10px;padding:12px 16px}} .stat b{{font-size:22px;display:block}}
.card{{background:#26201c;border-left:6px solid;border-radius:10px;padding:16px 20px;margin-bottom:18px}}
.head{{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap}} h2{{margin:0;font-size:18px}}
.badge{{color:#000;font-weight:700;padding:4px 10px;border-radius:999px;font-size:13px}}
.action{{margin:8px 0 12px}} table{{width:100%;border-collapse:collapse;font-size:14px}}
th{{text-align:left;color:#aaa;font-weight:500;padding:4px 8px 4px 0;white-space:nowrap}} td{{padding:4px 16px 4px 0}}
.shots{{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:12px}}
figure{{margin:0}} img{{width:100%;border-radius:6px}} figcaption{{color:#aaa;font-size:13px;margin-top:4px}}
a{{color:#ffb74d}} .more{{background:#26201c;border-radius:10px;padding:10px 16px;margin:0 0 18px}} @media(max-width:640px){{.shots{{grid-template-columns:1fr}}}}
</style></head><body><div class="wrap">
<h1>{title}</h1>
<div class="sub">Generated {datetime.now().strftime("%Y-%m-%d %H:%M")} &middot; research prototype, not a certified fire alarm</div>
<div class="summary">
  <div class="stat"><b>{len(all_rows)}</b>incidents in total</div>
  <div class="stat"><b>{sum(1 for r in all_rows if int(r['peak_level']) >= 3)}</b>fire-department level (L3+)</div>
  <div class="stat"><b style="color:{LEVEL_COLORS[worst]}">L{worst}</b>worst level</div>
</div>
{note}
{body}
{note if len(rows) > 3 else ""}
</div></body></html>"""
    with open(out, "w") as f:
        f.write(page)
    return out
