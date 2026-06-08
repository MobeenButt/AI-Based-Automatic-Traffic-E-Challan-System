# Smart Traffic E-Challan System

Automatic violation detection for motorcyclists riding without helmets.
Detects → Tracks → Reads plate → Saves evidence → Dashboard for review.

---

## What The System Does

1. Takes a traffic video as input
2. Detects motorcycles using YOLOv8 (COCO pretrained — no training needed)
3. Detects helmet/no-helmet on each motorcycle crop (custom trained model)
4. On violation: detects license plate, runs OCR, saves annotated evidence frame
5. Stores challan in SQLite database
6. Flask dashboard for officer to approve/reject challans

---

## Step-by-Step Setup

### Step 1 — Install Dependencies (local machine)
```
pip install -r requirements.txt
```

### Step 2 — Get Datasets (Roboflow — free account needed)
1. Go to https://roboflow.com → create free account
2. Get your API key from Account Settings
3. Helmet dataset: https://universe.roboflow.com/gw-khadatkar-and-sv-wasule/helmet-and-no-helmet-rider-detection
4. Plate dataset: https://universe.roboflow.com/license-plate-yf8bv/pakistan-license-plate-detection

### Step 3 — Train Models (Google Colab)
1. Open `colab_training.ipynb` in Google Colab
2. Runtime → Change runtime type → **T4 GPU**
3. Paste your Roboflow API key in Cell 2
4. Run cells 1–9 in order
5. Both models save to your Google Drive automatically

### Step 4 — Copy Models Locally
After Colab training, download from Drive and place:
```
models/helmet_detection/best.pt   ← from helmet training
models/plate_detection/best.pt    ← from plate training
```

### Step 5 — Add Input Video
Place your traffic video at:
```
datasets/videos/input.mp4
```
(Any motorcycle traffic video works. Try YouTube → yt-dlp to download.)

### Step 6 — Run the Pipeline
```
python main.py --check          # verify models + video exist
python main.py                  # run detection on video
python main.py --video path.mp4 # use custom video path
```

### Step 7 — View Dashboard
```
python main.py --dashboard
# Open http://localhost:5000
```

---

## Project Structure
```
Traffic_CV/
├── src/
│   ├── pipeline.py          Main orchestration loop
│   ├── vehicle_detection.py YOLOv8 COCO (finds motorcycles)
│   ├── motorcycle_filter.py Filters COCO class 3 only
│   ├── helmet_detection.py  Custom model (helmet/no_helmet)
│   ├── tracking.py          IoU-based multi-object tracker
│   ├── plate_detection.py   Custom plate detector
│   ├── ocr.py               EasyOCR on plate crops
│   ├── evidence.py          Annotated frame saver
│   └── frame_extraction.py  Video → frames at target FPS
├── dashboard/
│   ├── app.py               Flask officer panel
│   └── templates/index.html Review UI
├── config/config.yaml        All thresholds and paths
├── models/                   Place best.pt files here
├── output/
│   ├── challan.db           SQLite violations database
│   └── evidence/            Saved violation frames
├── train_helmet.py          Training script (run on Colab)
├── train_plate.py           Training script (run on Colab)
├── colab_training.ipynb     Full Colab notebook (start here)
└── main.py                  Entry point
```

---

## Models Used
| Task | Model | Source |
|------|-------|--------|
| Vehicle detection | YOLOv8m (COCO) | Pretrained — no training needed |
| Helmet detection | YOLOv8m fine-tuned | Train on Roboflow helmet dataset |
| Plate detection | YOLOv8m fine-tuned | Train on Pakistan plate dataset |
| OCR | EasyOCR | Pretrained — no training needed |
| Tracking | IoU tracker | Built-in — no training needed |
# AI-Based-Automatic-Traffic-E-Challan-System
