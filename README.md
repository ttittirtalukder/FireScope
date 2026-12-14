# FireScope

Real-time fire severity estimation from indoor camera feeds, with kitchens as the primary test case.

FireScope detects fire, smoke, people and the stove/oven in each frame, tracks how the fire changes over time (growth, flicker, smoke build-up, unattended time), and rates danger on a five-level scale based on fire-service fire-spread categories, with a recommended action.

| Level | Score | Situation | Action |
|---|---|---|---|
| L0 | 0–1 | No fire, or controlled cooking flame | None |
| L1 | 2–3 | Small fire, person present | Keep watching |
| L2 | 4–6 | Unattended or growing | Alert occupant, extinguish |
| L3 | 7–8 | Spreading within the room, heavy smoke | Evacuate, call fire department |
| L4 | 9–10 | Room involvement, flashover risk | Emergency dispatch |

Course project, Stevens Institute of Technology. Advisor: Prof. Hong Man.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Pipeline

| Step | Command | Output |
|---|---|---|
| 1. Data | Unzip each YOLO-format dataset into its own folder under `data/` (e.g. `data/dfire/`, `data/homefire/`, `data/kitchen/`), then `python merge_datasets.py` (or `python prepare_data.py` for D-Fire alone) | `data/merged/`, `data/data.yaml` |
| 2. Detector | `python train_detector.py --quick` (first result) or `python train_detector.py` (full) | `models/best.pt`, test mAP |
| 3. Features | Put clips in `videos/`, then `python extract_features.py` | `results/features.csv` |
| 4. Labels | Copy `labels_template.csv` to `labels.csv`, one row per clip segment (level 0–4) | `labels.csv` |
| 5. Severity | `python train_severity.py` | `results/results_table.csv`, plots, `models/severity_gbm.joblib` |
| 6. Demo | `python demo_live.py --source 0` (webcam) or `--source videos/clip.mp4 --save outputs/demo.mp4` | live overlay, plus an incident log |
| 7. Incidents | Written automatically during the demo; opens when you quit | `outputs/incidents/report.html`, `incidents.csv`, per-incident snapshots and clips |
| Optional | `python make_hard_negatives.py <clips>` then `python train_detector.py --finetune --quick` | fewer look-alike false alarms (e.g. pet fur) |

## Datasets

- D-Fire ([gaiasd/DFireDataset](https://github.com/gaiasd/DFireDataset), Kaggle copy `sayedgamal99/smoke-fire-detection-yolo`)
- Home Fire Dataset (Kaggle `pengbo00/home-fire-dataset`)
- Kitchen safety (Roboflow Universe `kitchenguard-ai`, exported as YOLOv8)
- Own normal-cooking clips for the false-alarm test

## Files

| File | Purpose |
|---|---|
| `firescope_core.py` | Per-frame and temporal features, severity rules, classifier, metrics |
| `merge_datasets.py` | Merges several datasets into two classes (smoke, fire) |
| `prepare_data.py` | Single-dataset alternative: D-Fire only |
| `check_homefire.py` | Draws Home Fire labels on sample images to verify the class order |
| `train_detector.py` | Fine-tunes YOLOv8n on fire and smoke (Apple GPU, NVIDIA GPU or CPU) |
| `extract_features.py` | Runs both detectors over videos and saves features |
| `train_severity.py` | Trains the cost-sensitive classifier, baselines and ablation |
| `demo_live.py` | Real-time webcam or video demo, with zoom on the fire and purple boxes for pets |
| `alarm.py` | Alarm sound (standard temporal-3 fire-alarm pattern) and pop-up warnings: chime at level 2, evacuation alarm at levels 3–4. Test with `python alarm.py` |
| `incidents.py` | Incident logger: snapshots, clip with pre-roll, CSV and HTML report |
| `make_hard_negatives.py` | Optional: collects look-alike frames (no fire) and measures false alarms before vs after fine-tuning |

Datasets, videos and model weights are not stored in this repository (see `.gitignore`).

## Safety note

FireScope is a research prototype for decision support, not a certified fire alarm. It is tuned to prefer false alarms over missed fires, so look-alikes such as orange or fluffy pet fur can still trigger an alert. No real fires were started to collect data.
