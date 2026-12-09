# FireScope Web

Project showcase website and interactive live demo for **FireScope** — context-aware kitchen fire detection, 5-second temporal tracking, and graduated severity classification (`L0`–`L4`).

## Run Locally (Works Immediately in Demo / Rule-Based Mode)

```bash
python3 app.py
```

Then open http://127.0.0.1:5001 in your browser.

## Plug In Your Trained Weights (Full YOLO + GBM Mode)

1. Place your trained models in `models/`:
   - `models/best.pt` (fine-tuned D-Fire fire & smoke YOLO weights)
   - `models/severity_gbm.joblib` (optional trained `GradientBoostingClassifier`)
   - `models/yolov8n.pt` (optional local copy; otherwise Ultralytics downloads it automatically)
2. Install the vision dependencies from `requirements.txt`:
   ```bash
   pip install -r requirements.txt
   ```
3. Restart `python3 app.py`. The top status pill will automatically switch to **YOLO + GBM Ready**.

## Hosting Online

- **Docker / Cloud Run / Hugging Face Spaces (Docker)**:
  ```bash
  docker build -t firescope-web .
  docker run -p 7860:7860 firescope-web
  ```
- **Render / Railway**:
  Point to this directory using `requirements-web.txt` (or `requirements.txt` if including `ultralytics`) and start command from `Procfile`:
  `gunicorn -w 1 --threads 4 -b 0.0.0.0:$PORT app:app`
  *(Use 1 worker `-w 1` so each browser session keeps its in-memory `TemporalTracker` and `Smoother` state.)*
