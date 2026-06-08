# 🚦 AI-Based Automatic Traffic E-Challan System
### Computer Vision Project — 6th Semester

---

## THE PROBLEM

> **Every day, thousands of motorcyclists ride without helmets on Pakistani roads — and most go unnoticed.**

Manual traffic enforcement is:
- **Inconsistent** — officers cannot monitor all roads simultaneously
- **Prone to corruption** — human-issued challans are easy to dispute or avoid
- **Slow** — violators often escape before action is taken

**This system automates the entire process end-to-end using AI.**

---

## OUR SOLUTION

```
Video Feed  ──►  Detect Motorcycle  ──►  Check Helmet  ──►  Read Plate  ──►  Issue Challan
```

A real-time pipeline that:
1. Detects motorcycles using **YOLOv8** (COCO pretrained)
2. Classifies **helmet / no helmet** using a custom-trained YOLOv8m model
3. Detects and reads the **license plate** using YOLOv8 + EasyOCR
4. Saves **annotated evidence frames** automatically
5. Generates a **PDF e-challan** with fine amount of **PKR 2,000**
6. Officers review via a **Flask web dashboard**

---

## DATASETS USED

| Model | Dataset | Images | Source |
|---|---|---|---|
| Helmet Detection | GW Khadatkar Helmet Dataset | ~800 | Roboflow Universe |
| Helmet Detection | Bike Helmet Detection | 1,371 | Roboflow Universe |
| Plate Detection | Pakistan License Plate Detection | 6,161 | Roboflow Universe |
| Vehicle Detection | COCO (pretrained) | 330K | MS COCO |

**Augmentation applied:** Brightness ±40%, Horizontal flip, Mosaic, MixUp, Perspective warp, Random erasing (occlusion simulation)

---

## MODEL ARCHITECTURE

```
┌─────────────────────────────────────────────────────┐
│                   YOLOv8m Backbone                  │
│         (CSP + C2f + SPPF + PANet neck)             │
└────────────────────┬────────────────────────────────┘
                     │  Transfer Learning from COCO
          ┌──────────┴──────────┐
          │                     │
   ┌──────▼──────┐       ┌──────▼──────┐
   │   Helmet    │       │    Plate    │
   │  Detector   │       │  Detector   │
   │ 2 classes   │       │  1 class    │
   │helmet/no_hel│       │  license_   │
   │    met      │       │   plate     │
   └─────────────┘       └──────┬──────┘
                                │
                         ┌──────▼──────┐
                         │  EasyOCR   │
                         │ + Char Fix │
                         │ (Pak fmt)  │
                         └─────────────┘
```

**Why YOLOv8m?**
- Single-stage detector → real-time capable
- Transfer learning → high accuracy with small dataset
- 21MB model size → deployable on edge devices

---

## TRAINING STRATEGY

| Parameter | Helmet Model | Plate Model |
|---|---|---|
| Base Model | YOLOv8m.pt (pretrained) | YOLOv8m.pt (pretrained) |
| Epochs | 100 | 80 |
| Image Size | 640×640 | 640×640 |
| Batch Size | 16 | 16 |
| Optimizer | SGD (momentum=0.937) | SGD |
| Learning Rate | 0.01 → 0.001 (cosine) | 0.01 → 0.001 |
| Early Stopping | patience=20 | patience=15 |
| Augmentation | Mosaic, MixUp, CLAHE | Mosaic, perspective |
| Platform | Google Colab T4 GPU | Google Colab T4 GPU |

---

## SYSTEM PIPELINE

```
┌──────────┐    ┌────────────────┐    ┌─────────────────┐
│  Video   │───►│  Frame Extract │───►│  Motorcycle     │
│  Input   │    │  (every 5th)   │    │  Detection      │
└──────────┘    └────────────────┘    │  (COCO YOLOv8)  │
                                      └────────┬────────┘
                                               │
                                      ┌────────▼────────┐
                                      │ Helmet Detection│
                                      │  (Custom YOLOv8)│
                                      └────────┬────────┘
                                               │
                              ┌────────────────┴────────────────┐
                              │                                  │
                     ┌────────▼────────┐              ┌─────────▼────────┐
                     │  VIOLATION ❌   │              │  NO VIOLATION ✅  │
                     │  No Helmet      │              │   Helmet worn     │
                     └────────┬────────┘              └──────────────────┘
                              │
                     ┌────────▼────────┐
                     │ Plate Detection │
                     │ (Custom YOLOv8) │
                     └────────┬────────┘
                              │
                     ┌────────▼────────┐
                     │  EasyOCR + Fix  │
                     │  "AUZ-3086"     │
                     └────────┬────────┘
                              │
                     ┌────────▼────────┐
                     │ Save Evidence   │
                     │ Frame + SQLite  │
                     └────────┬────────┘
                              │
                     ┌────────▼────────┐
                     │  Flask Dashboard│
                     │  PDF Challan    │
                     │  PKR 2,000 Fine │
                     └─────────────────┘
```

---

## KEY INNOVATION

### 3-Layer Plate Reading Strategy
Traditional systems fail when the plate model misses. Ours has fallbacks:

```
Layer 1 — Plate model crop → upscale 3-8x → EasyOCR
     ↓ fails
Layer 2 — Bottom 40% of frame → resize to 700px → EasyOCR  
     ↓ both give result
Apply positional character correction:
  Letter zone: 0→O, 1→I, 2→Z, 5→S
  Digit zone:  O→0, I→1, Z→2, S→5, A→4
```

### IoU-Based Multi-Object Tracker (No external dependency)
Custom lightweight tracker assigns persistent IDs to bikes across frames — prevents duplicate challans for the same violator.

---

## RESULTS

| Metric | Helmet Model | Plate Model |
|---|---|---|
| mAP@50 | ~82% | ~96% |
| Precision | ~85% | ~95% |
| Recall | ~79% | ~90% |
| Inference Time | ~4s/frame (CPU) | ~4s/frame (CPU) |

> Note: Inference time is on CPU (no GPU). With GPU, expected < 0.1s/frame.

---

## DASHBOARD FEATURES

| Feature | Description |
|---|---|
| 📋 Challan Table | All violations with evidence thumbnails |
| ✅ Approve / ❌ Reject | Officer review workflow |
| 📄 PDF Download | Professional e-challan with PKR 2,000 fine |
| 🔍 Analyze Image | Upload any bike photo → instant detection |
| 🎬 Analyze Video | Upload traffic video → live violation feed |
| 📊 Stats Bar | Total / Pending / Approved / Rejected counts |
| 🖼️ Lightbox | Click evidence image to view fullscreen |
| 🔎 Filter Tabs | Filter by status |

---

## TECH STACK

```
Computer Vision  │  YOLOv8 (Ultralytics), OpenCV, EasyOCR
Backend          │  Python 3.11, Flask 3.0
Database         │  SQLite 3
PDF Generation   │  ReportLab 4.5
Frontend         │  HTML5, CSS3, Vanilla JS (SSE streaming)
Training         │  Google Colab, T4 GPU, Roboflow
```

---

## TEAM

> 6th Semester — Computer Vision Course
> Department of Computer Science

---

*"From camera to challan — fully automated, fully documented."*
