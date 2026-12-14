"""
Fill videos/sources.csv with each video's real title and channel (looked up on
YouTube), and write IEEE-style reference entries for the report.

    python make_sources.py
    python make_sources.py --first-ref 14     # number the entries [14], [15], ...

Outputs
  videos/sources.csv                       file, title, channel, url, date_accessed, used_as
  results/report/video_references.txt      IEEE reference entries, ready to paste

Videos that are not on YouTube (NIST, your own clips) are listed in MANUAL below:
fill in their details there once, then run again.
"""
import argparse
import csv
import datetime as dt
import json
import os
import ssl
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))

# file -> (YouTube id, what it is used for in the evaluation)
YOUTUBE = {
    "kitchen_demo.mp4": ("nSLtFHdCLWw", "real fire"),
    "yt01_inside_edition_kitchen_fire.mp4": ("AFwkGTEles8", "real fire"),
    "cf01_kettle_wood_stove.mp4": ("dvYGhNkIfLU", "controlled flame"),
    "cf02_wok_wood_stove.mp4": ("Rfc6uDeEBKU", "controlled flame"),
    "nf01_sunrise_sunset_timelapse.mp4": ("OckPduwD_o8", "look-alike (no flame)"),
    "nf02_golden_hour_short.mp4": ("oJlNDvkYEi8", "look-alike (no flame)"),
    "nf03_nyc_sunset_cityscape.mp4": ("BN5dc3FbY3U", "look-alike (no flame)"),
    "nf04_people_walking_cats.mp4": ("9C1leq--_wM", "look-alike (no flame)"),
    "nf05_talkative_stray_cat.mp4": ("ePuIFfU8i4w", "look-alike (no flame)"),
    "nf06_people_walking.mp4": ("ORrrKXGx2SE", "look-alike (no flame)"),
    "nf07_chickens.mp4": ("dFZa2KZ4fG4", "look-alike (no flame)"),
}

# Not on YouTube, or source not known to this script: fill these in by hand.
# Leave a field as "" if you do not know it; the entry is then marked TODO.
MANUAL = {
    "nist_kitchen.mp4": {
        # If you find the exact test name on the FCD page, put it in "title".
        "title": "Fire Calorimetry Database (FCD): full-scale kitchen fire test",
        "channel": "National Institute of Standards and Technology",
        "url": "https://www.nist.gov/laboratories/tools-instruments/fire-calorimetry-database-fcd",
        "used_as": "real fire, kitchen (timelapse case study)",
        "kind": "dataset",
    },
    "kitchen_fire_02.mp4": {
        "title": "360\u00b0 video of a replica museum collection storage room fire",
        "channel": "National Institute of Standards and Technology",
        "url": "https://www.nist.gov/video/360deg-video-replica-museum-collection-storage-room-fire",
        "used_as": "real fire, room (360\u00b0 camera)",
        "kind": "video",
    },
}


def oembed(video_id):
    url = "https://www.youtube.com/oembed?format=json&url=" + urllib.parse.quote(
        f"https://www.youtube.com/watch?v={video_id}", safe="")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:                        # python.org Python on macOS has no certificates until installed
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        ctx = ssl.create_default_context()
    with urllib.request.urlopen(req, timeout=15, context=ctx) as r:
        d = json.load(r)
    return d.get("title", ""), d.get("author_name", "")


def ieee_entry(n, channel, title, url, accessed, kind="video"):
    acc = accessed.strftime("%b. %d, %Y").replace("May.", "May").replace("Jun.", "June").replace("Jul.", "July")
    who = channel or "TODO: author/channel"
    ttl = title or "TODO: title"
    if "youtube.com" in (url or ""):
        return f"[{n}] {who}, \u201c{ttl},\u201d YouTube. [Online Video]. Available: {url}. Accessed: {acc}."
    if url:
        return f"[{n}] {who}, \u201c{ttl}.\u201d [Online]. Available: {url}. Accessed: {acc}."
    return f"[{n}] {who}, \u201c{ttl},\u201d unpublished video recording, {accessed.year}."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--first-ref", type=int, default=1, help="number of the first reference entry")
    args = ap.parse_args()
    today = dt.date.today()
    vdir = os.path.join(HERE, "videos")
    present = set(os.listdir(vdir)) if os.path.isdir(vdir) else set()

    rows, refs, n = [], [], args.first_ref
    for f, (vid, used) in YOUTUBE.items():
        url = f"https://www.youtube.com/watch?v={vid}"
        try:
            title, channel = oembed(vid)
            status = "ok"
        except Exception as e:                    # removed / private / no internet
            title, channel, status = "", "", f"lookup failed ({type(e).__name__})"
        mark = "" if f in present else "   (file not in videos/)"
        print(f"{f:40s} {status:8s} {channel[:28]:28s} {title[:50]}{mark}")
        rows.append({"file": f, "title": title, "channel": channel, "url": url,
                     "date_accessed": today.isoformat(), "used_as": used})
        refs.append((f, ieee_entry(n, channel, title, url, today)))
        n += 1

    for f, m in MANUAL.items():
        todo = [k for k in ("title", "channel", "url") if not m[k]]
        print(f"{f:40s} {'manual':8s} " + ("fill in " + ", ".join(todo) + " in MANUAL" if todo else "ok"))
        rows.append({"file": f, "title": m["title"], "channel": m["channel"], "url": m["url"],
                     "date_accessed": today.isoformat(), "used_as": m["used_as"]})
        refs.append((f, ieee_entry(n, m["channel"], m["title"], m["url"], today, m["kind"])))
        n += 1

    out = os.path.join(vdir, "sources.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "title", "channel", "url", "date_accessed", "used_as"])
        w.writeheader()
        w.writerows(rows)

    rdir = os.path.join(HERE, "results", "report")
    os.makedirs(rdir, exist_ok=True)
    rpath = os.path.join(rdir, "video_references.txt")
    with open(rpath, "w") as fh:
        fh.write("IEEE reference entries for the evaluation videos (check each one before pasting).\n")
        fh.write("Group them in the report's data section, e.g. 'Test videos [a]-[b]'.\n\n")
        for f, r in refs:
            fh.write(f"{r}\n    ({f})\n")
    print(f"\nSaved {out}\nSaved {rpath}")
    if any("TODO" in r for _, r in refs):
        print("Some entries say TODO: fill those in MANUAL at the top of this script, then run it again.")


if __name__ == "__main__":
    main()
