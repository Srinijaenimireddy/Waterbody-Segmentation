# Water Body Segmentation from Satellite Imagery

Satellite image segmentation to detect and map water bodies using DeepLabV3+ with ResNet50 backbone, trained on Sentinel-2 imagery. Deployed as a FastAPI inference service with Docker.

---

## Project Overview

- **Task** — Binary segmentation of water bodies from satellite imagery
- **Dataset** — Sentinel-2 satellite images (2841 images + masks)
- **Model** — DeepLabV3+ with ResNet50 backbone
- **Best Model** — Run 3 (Partial Finetune + Focal Loss)
- **Test IOU** — 0.8609
- **Test Accuracy** — 0.9643
- **Experiment Tracking** — Weights & Biases (W&B)

---

## Repository Structure

```
water-body-segmentation/
├── app/
│   ├── main.py           ← FastAPI routes
│   ├── model.py          ← Model loading and inference
│   ├── utils.py          ← Patch-based inference pipeline
│   ├── Exceptions.py     ← Custom validation exception
├── Model/                ← Place .pth file here
├── inputs/               ← Saved input images (auto created)
├── outputs/              ← Saved predicted masks (auto created)
├── Dockerfile
├── requirements.txt
└── .gitignore
```

---

## Model Weights

Download `Run3_partial_focal_25epoch_best.pth` from Google Drive:

🔗 **[Download Model Weights](<https://drive.google.com/file/d/1xmX_bfbGYrevnSK5PPYPQgUKxwvTTD7R/view?usp=sharing>)**

Place it in the `Model/` folder:
```
water-body-segmentation/
└── Model/
    └── Run3_partial_focal_25epoch_best.pth
```

---

## Run with Docker (Recommended)

### Prerequisites
- [Docker Desktop](https://www.docker.com/products/docker-desktop)

### Steps

```bash
# 1. Clone the repo
git clone https://github.com/srinijaenimireddy/Waterbody-Segmentation.git
cd Waterbody-Segmentation

# 2. Download model weights and place in model/ folder

# 3. Build Docker image
docker build -t water-segmentation .

# 4. Run the container
docker run -p 8000:8000 water-segmentation
```

Open in browser:
- **API Docs** → http://localhost:8000/docs

---

## Run Locally (Without Docker)

### Prerequisites
- Python 3.11+

### Steps

```bash
# 1. Clone the repo
git clone https://github.com/srinijaenimireddy/Waterbody-Segmentation.git
cd Waterbody-Segmentation

# 2. Download model weights and place in model/ folder

# 3. Create virtual environment
python -m venv venv

# 4. Activate it
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac / Linux

# 5. Install dependencies
pip install -r requirements.txt

# 6. Start the server
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open in browser:
- **API Docs** → http://localhost:8000/docs

---

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Web upload interface |
| `/health` | GET | Model status and device info |
| `/predict` | POST | Upload image → returns mask as PNG |
| `/predict/json` | POST | Upload image → returns JSON with water coverage % |

### Input Constraints
| Constraint | Value |
|---|---|
| Accepted formats | JPG, PNG, TIFF |
| Channels | RGB only |
| Minimum size | 300 × 300 pixels |
| Maximum size | 8000 × 8000 pixels |


---

## Inference Optimizations

- **Patch-based inference** — Image split into overlapping 300×300 patches (50% overlap) so the model handles any image size without quality loss
- **Overlap averaging** — Predictions averaged in overlap zones for smooth boundaries with no hard edges
- **Batch processing** — Patches processed in batches of 8 to prevent memory overflow
- **Input validation** — File type, size, and channel checks before inference to fail fast with clear error messages

---

## Experiments

| | Run 1 | Run 2 | Run 3 | Run 4 |
|---|---|---|---|---|
| Encoder Freezing | Full finetune | Full finetune | Partial finetune | Partial finetune |
| Train Loss | Focal | Scheduled (Focal→Focal+Dice) | Focal | Focal |
| Regularization | Dropout | Dropout | Dropout | Dropout + DropBlock |
| Best Val Loss | 0.0381 | 0.0466 | 0.0391 | 0.0420 |
| Mean IOU | 0.8756 | 0.8446 | 0.8753 | 0.8672 |
| Accuracy | 0.9669 | 0.9579 | 0.9662 | 0.9651 |
| Precision | 0.9507 | 0.9146 | 0.9389 | 0.9617 |
| Recall | 0.9177 | 0.9155 | 0.9287 | 0.8987 |
| Epochs Run | 50 | 23 | 39 | 47 |

**Best Model — Run 3** selected based on highest Recall score and smooth stable training loss.

---

## Test Results (Run 3)

| Metric | Value |
|---|---|
| Test Loss | 0.0410 |
| Mean IOU | 0.8609 |
| Accuracy | 0.9643 |
| Precision | 0.9443 |
| Recall | 0.9061 |

---

## Experiment Tracking

All training runs tracked on Weights & Biases:

🔗 **[View W&B Project](<https://wandb.ai/srinijaenimireddy-iit-bombay/Water-Segmentation?nw=nwusersrinijaenimireddy>)**

---

---

## Author

**Srinija Enimireddy** | Data Scientist Intern Assignment
