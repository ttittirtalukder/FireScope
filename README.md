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
| 1. Data | Download the Kaggle copy of D-Fire (linked from [gaiasd/DFireDataset](https://github.com/gaiasd/DFireDataset)), unzip into `data/dfire/`, then `python prepare_data.py` | `data/data.yaml` |
| 2. Detector | `python train_detector.py --quick` (first result) or `python train_detector.py` (full) | `models/best.pt`, test mAP |
| 3. Features | Put clips in `videos/`, then `python extract_features.py` | `results/features.csv` |
| 4. Labels | Copy `labels_template.csv` to `labels.csv`, one row per clip segment (level 0–4) | `labels.csv` |
| 5. Severity | `python train_severity.py` | `results/results_table.csv`, plots, `models/severity_gbm.joblib` |
| 6. Demo | `python demo_live.py --source 0` (webcam) or `--source videos/clip.mp4 --save outputs/demo.mp4` | live overlay |

## Files

| File | Purpose |
|---|---|
| `firescope_core.py` | Per-frame and temporal features, severity rules, classifier, metrics |
| `prepare_data.py` | Finds dataset splits, writes `data/data.yaml` |
| `train_detector.py` | Fine-tunes YOLOv8n on fire and smoke (Apple GPU, NVIDIA GPU or CPU) |
| `extract_features.py` | Runs both detectors over videos and saves features |
| `train_severity.py` | Trains the cost-sensitive classifier, baselines and ablation |
| `demo_live.py` | Real-time webcam or video demo |

Datasets, videos and model weights are not stored in this repository (see `.gitignore`).

## Safety note

FireScope is a research prototype for decision support, not a certified fire alarm. No real fires were started to collect data.
