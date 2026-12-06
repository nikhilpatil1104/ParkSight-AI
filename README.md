# ParkSight AI - Parking Lot Occupancy & Violation Detection

> Computer Vision + AI | UMBC Data Science Project

---

## Project Structure

```
parking_lot_system/
├── backend/
│   ├── detector.py          # YOLO inference wrapper + heuristic fallback
│   ├── lot_config.py        # Lot layout: space bboxes, zones
│   ├── rule_engine.py       # Violation rules R1–R4
│   ├── annotator.py         # Draws colour-coded overlays on images
│   ├── batch_processor.py   # Runs the full pipeline on 1 or N frames
│   ├── exporter.py          # CSV export helpers
│   ├── demo_data.py         # Synthetic image generator (no camera needed)
│   └── requirements.txt
├── frontend/
│   ├── app.py               # Streamlit dashboard
│   └── requirements.txt
├── requirements.txt          # Combined
└── README.md
```

---

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> YOLO is optional. The app works out-of-the-box using a pixel-brightness
> heuristic so you can demo it without any trained weights.

### 2. Run the Streamlit app

```bash
streamlit run frontend/app.py
```

---

## Modes

| Mode | What it does |
|------|-------------|
| **Single Image** | Upload one frame or click "Run demo" for a synthetic lot |
| **Batch / Time-lapse** | Upload multiple frames to see occupancy trend over time |
| **Live Demo** | Simulates a live camera feed — click "Next frame" to advance |

---

## Using a Real YOLO Model

1. Train YOLOv8 on [PKLot](https://web.inf.ufpr.br/vri/databases/parking-lot-database/)
   or [CNRPark](http://cnrpark.it/) datasets.
2. Put the best weights somewhere, e.g. `backend/models/best.pt`.
3. Enter that path in the sidebar "YOLO weights path" field.

The model should detect **vehicles** (class 0 = car / 2 = truck is fine).
The rule engine maps vehicle detections to preconfigured space bboxes via IoU.

---

## Violation Rules

| Rule | Trigger | Action |
|------|---------|--------|
| R1 | Space occupied | Mark occupied in layout grid |
| R2 | Restricted zone (fire lane, reserved, handicap) + occupied | Flag as "Unauthorized Parking" |
| R3 | Occupancy ≥ 90% | "Lot Full" alert banner |
| R4 | Same space flagged across ≥ 3 consecutive frames | Escalate to "Persistent Violation" |

---

## Extending the Layout

Edit `backend/lot_config.py` → `DEFAULT_LAYOUT`.
Each space entry:

```python
{
    "id":   "A1",           # unique string
    "bbox": [x1, y1, x2, y2],  # pixels at 1280×720 reference resolution
    "zone": "standard",     # standard | reserved | fire_lane | handicap
    "row":  "A",
}
```

Bboxes are automatically scaled to match any uploaded image resolution.

---

## CSV Exports

- **Space report** - per-space status, confidence, zone for one frame
- **Violation log** - space ID, zone, timestamp, persistent flag
- **Batch summary** - occupancy % and violation count per frame
