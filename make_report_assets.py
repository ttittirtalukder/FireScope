"""
Report-ready figures and tables in IEEE style, drawn from your own result files.

    pip install python-docx        (once, for the Word tables)
    python make_report_assets.py

Needs (already made by evaluate_levels.py and report_metrics.py):
  results/features.csv, labels_frames.csv, results/confidence_intervals.csv,
  results/binary_metrics.csv, results/far_by_group.csv, results/time_to_alert.csv

Writes results/report/
  fig_confusion.png/.pdf       one IEEE column wide (3.5 in)
  fig_errors_ci.png/.pdf       missed emergencies and false alarms with 95% ranges
  fig_far_by_group.png/.pdf    false alarms by video type
  fig_timeline.png/.pdf        your labels vs flame-only vs FireScope on one fire video
  fig_nist_firetime.png/.pdf   NIST alert times on the fire-time clock
  tables_for_report.docx       Tables II-V formatted IEEE-style (caption above, Times 8 pt)

Style: Times-like serif, 8 pt text, 300 dpi PNG (for Word) and vector PDF, colours that
stay distinct in greyscale. The same colour always means the same version.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(RES, "report")
TIMELINE_CLIP = "kitchen_fire_02.mp4"      # change to show another video

# Copied from your detector test run (python -c "...val(split='test')...", 13 Dec 2026).
DETECTOR = [  # class, images, instances, P, R, mAP50, mAP50-95
    ("Smoke", 2709, 3021, 0.800, 0.737, 0.804, 0.486),
    ("Fire", 1989, 3802, 0.746, 0.653, 0.738, 0.408),
    ("All", 5657, 6823, 0.773, 0.695, 0.771, 0.447),
]

COL1, COL2 = 3.5, 7.16                       # IEEE single / double column width (in)
VCOL = {"(a)": "#9e9e9e", "(b)": "#f4a259", "(c)": "#b23a1e", "(d)": "#4a6fa5"}
VTICK = {"(a)": "Flame\nonly", "(b)": "No\npersist.", "(c)": "FireScope\n(full)", "(d)": "+GBM"}
VSHORT = {"(a) Flame size only": "Flame size only", "(b) FireScope, no persistence": "No persistence",
          "(c) FireScope (full)": "FireScope (full)", "(d) FireScope + GBM": "FireScope + GBM"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "savefig.dpi": 300, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    plt.close(fig)
    print("  ", name)


def vcolor(v):
    return VCOL.get(v[:3], "#333333")


# ------------------------------------------------------------------ data
def labelled_frames():
    import evaluate_levels as ev
    feat = pd.read_csv(os.path.join(RES, "features.csv")).reset_index(drop=True)
    lab = pd.read_csv(os.path.join(HERE, "labels_frames.csv"))
    lab = lab[lab["level"] >= 0]
    feat = ev.add_versions(feat, hold_sec=0.5)
    return feat, ev.join_labels(feat, lab)


# ------------------------------------------------------------------ figures
def fig_confusion(data):
    y, p = data["level"].values, data["(c) FireScope (full)"].values
    cm = np.zeros((5, 5), int)
    for a, b in zip(y, p):
        cm[a, b] += 1
    row = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(COL1, 2.9))
    ax.imshow(row, cmap="Oranges", vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{cm[i, j]}\n({row[i, j]:.0%})", ha="center", va="center", fontsize=6.5,
                    color="white" if row[i, j] > 0.55 else "black")
    ax.set_xticks(range(5), [f"L{k}" for k in range(5)])
    ax.set_yticks(range(5), [f"L{k} ({cm[k].sum()})" for k in range(5)])
    ax.set_xlabel("FireScope level")
    ax.set_ylabel("Human label (frames)")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    save(fig, "fig_confusion")


def fig_errors_ci():
    ci = pd.read_csv(os.path.join(RES, "confidence_intervals.csv"))
    metrics = [("Missed emergencies (MER)", "Missed emergencies"), ("False alarms (FAR)", "False alarms")]
    versions = list(dict.fromkeys(ci["Version"]))
    fig, axes = plt.subplots(1, 2, figsize=(COL1, 1.9), sharey=True)
    for ax, (m, title) in zip(axes, metrics):
        d = ci[ci["Metric"] == m].set_index("Version").loc[versions]
        x = np.arange(len(versions))
        err = np.vstack([d["Value"] - d["95% low"], d["95% high"] - d["Value"]]).clip(min=0)
        ax.bar(x, d["Value"], 0.65, color=[vcolor(v) for v in versions], yerr=err, capsize=2,
               error_kw={"elinewidth": 0.6, "capthick": 0.6})
        for xi, val, hi in zip(x, d["Value"], d["95% high"]):
            ax.text(xi, max(val, hi) + 0.015, f"{val:.2f}", ha="center", va="bottom", fontsize=6.5)
        ax.set_xticks(x, [VTICK.get(v[:3], v) for v in versions], fontsize=6.5)
        ax.set_title(title)
    axes[0].set_ylabel("Rate (95% range by video)")
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig_errors_ci")


def fig_far_by_group():
    d = pd.read_csv(os.path.join(RES, "far_by_group.csv"))
    groups = ["Look-alikes (no flame)", "Controlled flames", "Real fires"]
    groups = [g for g in groups if g in set(d["group"])]
    versions = list(dict.fromkeys(d["version"]))
    w = 0.8 / len(versions)
    fig, ax = plt.subplots(figsize=(COL1, 1.9))
    for k, v in enumerate(versions):
        for gi, g in enumerate(groups):
            r = d[(d.group == g) & (d.version == v)].iloc[0]
            xpos = gi + (k - (len(versions) - 1) / 2) * w
            ax.bar(xpos, r["FAR"], w * 0.95, color=vcolor(v), label=VSHORT.get(v, v) if gi == 0 else None)
            ax.text(xpos, r["FAR"] + 0.01, f"{int(r['false alarms'])}", ha="center", va="bottom", fontsize=6)
    n = {g: int(d[d.group == g]["normal frames"].iloc[0]) for g in groups}
    ax.set_xticks(range(len(groups)), [f"{g.replace(' (no flame)', '')}\n(n = {n[g]})" for g in groups])
    ax.set_ylabel("False-alarm rate")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "fig_far_by_group")


def fig_timeline(feat, data):
    clip = TIMELINE_CLIP if TIMELINE_CLIP in set(data["clip"]) else \
        data[data["level"] >= 3]["clip"].value_counts().index[0]
    g = feat[feat["clip"] == clip].sort_values("t")
    lab = data[data["clip"] == clip]
    fig, ax = plt.subplots(figsize=(COL1, 1.7))
    for v, off, ls in [("(a) Flame size only", -0.08, "-"), ("(c) FireScope (full)", 0.08, "-")]:
        ax.step(g["t"], g[v] + off, where="post", color=vcolor(v), lw=1.1, ls=ls, label=VSHORT[v])
    ax.scatter(lab["t_label"], lab["level"], s=7, color="black", zorder=5, label="Human label")
    ax.set_yticks(range(5), [f"L{k}" for k in range(5)])
    ax.set_xlabel("Video time (s)")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    save(fig, "fig_timeline")
    return clip


def fig_nist():
    nist = {"Smoke alarm": 12.63, "Pan ignition": 17.52, "Flashover": 26.87, "Peak HRR": 34.28}
    runs = [("Without persistence", [(19.48, "L1")]), ("With persistence", [(30.48, "L3"), (32.23, "L4")])]
    col = {"L1": "#e8b400", "L3": "#e0531f", "L4": "#b3171b"}
    fig, ax = plt.subplots(figsize=(COL1, 1.55))
    for k, (name, t) in enumerate(nist.items()):
        ax.axvline(t, color="#666", lw=0.6, ls="--")
        ax.text(t, 2.45 + 0.75 * (k % 2), f"{name} {t:.1f}", ha="center", va="bottom", fontsize=6.3,
                bbox=dict(fc="white", ec="none", pad=0.5))
    for y, (name, alerts) in zip([1.7, 0.7], runs):
        ax.hlines(y, 10, 36, color="#e5e5e5", lw=5, zorder=0)
        ax.text(9.6, y, name, ha="right", va="center", fontsize=7)
        for t, lv in alerts:
            ax.scatter(t, y, s=28, color=col[lv], zorder=3, edgecolor="white", lw=0.6)
            ax.text(t, y + 0.25, lv, ha="center", va="bottom", fontsize=6.5)
    ax.set_xlim(10, 36)
    ax.set_ylim(0.2, 3.6)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("NIST test time (min)")
    save(fig, "fig_nist_firetime")


# ------------------------------------------------------------------ Word tables
def word_tables(clip_rows):
    try:
        from docx import Document
        from docx.enum.table import WD_TABLE_ALIGNMENT
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.oxml import OxmlElement
        from docx.oxml.ns import qn
        from docx.shared import Pt
    except ImportError:
        print("  ! python-docx is not installed: pip install python-docx  (figures were still made)")
        return

    doc = Document()
    st = doc.styles["Normal"]
    st.font.name, st.font.size = "Times New Roman", Pt(8)

    def border(table):
        """IEEE look: rule above and below the table and under the header, no vertical lines."""
        tbl = table._tbl
        borders = OxmlElement("w:tblBorders")
        for edge, val in [("top", "single"), ("bottom", "single"), ("insideH", "nil"),
                          ("insideV", "nil"), ("left", "nil"), ("right", "nil")]:
            el = OxmlElement(f"w:{edge}")
            el.set(qn("w:val"), val)
            el.set(qn("w:sz"), "6")
            borders.append(el)
        tbl.tblPr.append(borders)
        for cell in table.rows[0].cells:
            tcPr = cell._tc.get_or_add_tcPr()
            b = OxmlElement("w:tcBorders")
            bt = OxmlElement("w:bottom")
            bt.set(qn("w:val"), "single")
            bt.set(qn("w:sz"), "4")
            b.append(bt)
            tcPr.append(b)

    def add(caption_no, caption, header, rows, note=None, bold_row=None):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(f"TABLE {caption_no}\n")
        r.font.size = Pt(8)
        r2 = p.add_run(caption.upper())
        r2.font.size = Pt(8)
        t = doc.add_table(rows=1, cols=len(header))
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for c, h in zip(t.rows[0].cells, header):
            c.text = h
            c.paragraphs[0].runs[0].bold = True
            c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        for i, row in enumerate(rows):
            cells = t.add_row().cells
            for j, (c, v) in enumerate(zip(cells, row)):
                c.text = str(v)
                c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
                if bold_row is not None and i == bold_row:
                    c.paragraphs[0].runs[0].bold = True
        for row in t.rows:
            for c in row.cells:
                for par in c.paragraphs:
                    par.paragraph_format.space_after = Pt(0)
                    par.paragraph_format.space_before = Pt(1)
                    for run in par.runs:
                        run.font.size = Pt(8)
                        run.font.name = "Times New Roman"
        border(t)
        if note:
            n = doc.add_paragraph(note)
            n.runs[0].font.size = Pt(7)
        doc.add_paragraph()

    add("II", "Detector results on the held-out test set",
        ["Class", "Images", "Instances", "P", "R", "mAP@.5", "mAP@.5:.95"],
        [(c, f"{i:,}", f"{n:,}", f"{p:.3f}", f"{r:.3f}", f"{m:.3f}", f"{m2:.3f}") for c, i, n, p, r, m, m2 in DETECTOR],
        bold_row=2)

    ci = pd.read_csv(os.path.join(RES, "confidence_intervals.csv"))
    tv = pd.read_csv(os.path.join(RES, "table_v.csv"), index_col=0)
    versions = [v for v in tv.index if v in set(ci["Version"])]

    def cell(v, m):
        r = ci[(ci.Version == v) & (ci.Metric == m)].iloc[0]
        return f"{r.Value:.3f} [{r['95% low']:.2f}, {r['95% high']:.2f}]"
    rows = [(VSHORT.get(v, v), cell(v, "Accuracy"), f"{tv.loc[v, 'Within 1 level']:.3f}",
             cell(v, "Mean level error (MAE)"), cell(v, "Missed emergencies (MER)"), cell(v, "False alarms (FAR)"))
            for v in versions]
    n = tv.iloc[0]
    add("III", "Severity rating on labelled video frames",
        ["Version", "Accuracy", "Within 1", "MAE", "MER", "FAR"], rows,
        note=(f"{int(n['Frames'])} labelled frames from {len(clip_rows)} videos "
              f"({int(n['L3-L4 frames'])} at L3-L4, {int(n['L0-L1 frames'])} at L0-L1). "
              "Brackets: 95% range from resampling whole videos (2,000 resamples)."),
        bold_row=[i for i, v in enumerate(versions) if v.startswith("(c)")][0])

    b = pd.read_csv(os.path.join(RES, "binary_metrics.csv"))
    rows = [(r["Cut-off"], VSHORT.get(r["Version"], r["Version"]), r.TP, r.FP, r.FN,
             f"{r.Precision:.3f}", f"{r.Recall:.3f}", f"{r.F1:.3f}") for _, r in b.iterrows()]
    add("IV", "Alarm decisions at two cut-offs",
        ["Cut-off", "Version", "TP", "FP", "FN", "Precision", "Recall", "F1"], rows)

    tta = pd.read_csv(os.path.join(RES, "time_to_alert.csv"))
    dcols = [c for c in tta.columns if c.endswith("delay (s)")]
    rows = [(r["clip"].replace(".mp4", ""), r["cut-off"], r["first human label (s)"],
             *[("n/a" if pd.isna(r[c]) else f"{r[c]:+.1f}") for c in dcols]) for _, r in tta.iterrows()]
    add("V", "Alert delay relative to the first human label (s)",
        ["Video", "Level", "Label at", *[VSHORT.get(c.replace(" delay (s)", ""), c) for c in dcols]], rows,
        note="Negative = earlier than the first human label. Labels are 2 s apart.")

    path = os.path.join(OUT, "tables_for_report.docx")
    doc.save(path)
    print("   tables_for_report.docx")


def main():
    os.makedirs(OUT, exist_ok=True)
    print("Figures:")
    feat, data = labelled_frames()
    fig_confusion(data)
    fig_errors_ci()
    fig_far_by_group()
    clip = fig_timeline(feat, data)
    fig_nist()
    print("Tables:")
    word_tables(sorted(data["clip"].unique()))
    print(f"\nAll in {OUT}  (timeline shows {clip})")
    print("Detector plots (PR curve, its confusion matrix) are in runs/detect/results/detector_test/")


if __name__ == "__main__":
    main()
