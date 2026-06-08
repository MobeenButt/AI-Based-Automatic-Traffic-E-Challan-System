"""
Single-image test — helmet + plate detection with robust 3-layer OCR.
Usage: python test_image.py [image_path]
       python test_image.py tests/test_bike.jpg
"""

import sys
import os
import cv2
import easyocr
import numpy as np
from ultralytics import YOLO

BASE         = os.path.dirname(os.path.abspath(__file__))
HELMET_MODEL = os.path.join(BASE, 'models', 'helmet_detection', 'best.pt')
PLATE_MODEL  = os.path.join(BASE, 'models', 'plate_detection',  'best.pt')
HELMET_CONF  = 0.15
OUTPUT_PATH  = os.path.join(BASE, 'result_image.jpg')

IMG_PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join(BASE, 'tests', 'test_bike.jpg')

if not os.path.exists(IMG_PATH):
    raise FileNotFoundError(f'Image not found: {IMG_PATH}')

# ── add src to path for shared modules ────────────────────────────────────────
sys.path.insert(0, BASE)
from src.ocr import enhance, read_plate_full_image

print(f'\nImage : {IMG_PATH}  ({os.path.getsize(IMG_PATH)//1024} KB)')
print('Loading models...')
helmet_model = YOLO(HELMET_MODEL)
plate_model  = YOLO(PLATE_MODEL)
reader       = easyocr.Reader(['en'], gpu=False, verbose=False)
print('Models loaded ✅\n')

frame        = cv2.imread(IMG_PATH)
annotated    = frame.copy()
h_img, w_img = frame.shape[:2]
print(f'Shape : {w_img}x{h_img}')

# ═══════════════════════════════════════════════════
# HELMET DETECTION — multi-scale + enhanced
# ═══════════════════════════════════════════════════
print('\n── Helmet Detection ──')

all_boxes = {}
for imgsz in [640, 1280]:
    res = helmet_model(frame, conf=HELMET_CONF, imgsz=imgsz, verbose=False)[0]
    for box in res.boxes:
        key = (round(float(box.xyxy[0][0]), -1),
               round(float(box.xyxy[0][1]), -1))
        if key not in all_boxes or float(box.conf[0]) > float(all_boxes[key].conf[0]):
            all_boxes[key] = box

# enhanced image pass
enh = enhance(frame)
res = helmet_model(enh, conf=HELMET_CONF, imgsz=640, verbose=False)[0]
for box in res.boxes:
    key = (round(float(box.xyxy[0][0]), -1),
           round(float(box.xyxy[0][1]), -1))
    if key not in all_boxes or float(box.conf[0]) > float(all_boxes[key].conf[0]):
        all_boxes[key] = box

# fallback: upper half only
if not all_boxes:
    upper = frame[:int(h_img * 0.55), :]
    res   = helmet_model(upper, conf=0.10, imgsz=640, verbose=False)[0]
    for box in res.boxes:
        key = (round(float(box.xyxy[0][0]), -1),
               round(float(box.xyxy[0][1]), -1))
        all_boxes[key] = box

no_helmet_found = False
helmet_found    = False
no_helmet_conf  = 0.0
helmet_conf_max = 0.0

for box in all_boxes.values():
    cls   = int(box.cls[0])
    label = helmet_model.names[cls]
    conf  = float(box.conf[0])
    x1, y1, x2, y2 = map(int, box.xyxy[0])
    print(f'  {label:12s} conf={conf:.3f}  bbox=[{x1},{y1},{x2},{y2}]  size={x2-x1}x{y2-y1}')
    color = (0, 200, 0) if cls == 0 else (0, 0, 255)
    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
    cv2.putText(annotated, f'{label} {conf:.2f}',
                (x1, max(y1 - 8, 14)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
    if cls == 1:
        no_helmet_found = True
        no_helmet_conf  = max(no_helmet_conf, conf)
    else:
        helmet_found    = True
        helmet_conf_max = max(helmet_conf_max, conf)

# conflict resolution
if no_helmet_found and helmet_found:
    if helmet_conf_max > no_helmet_conf * 1.1:
        print(f'  Conflict → helmet wins ({helmet_conf_max:.2f} > {no_helmet_conf:.2f})')
        no_helmet_found = False
    else:
        print(f'  Conflict → no_helmet wins ({no_helmet_conf:.2f} vs {helmet_conf_max:.2f})')
        helmet_found = False

if not all_boxes:
    print('  No detections found.')

# ═══════════════════════════════════════════════════
# PLATE DETECTION + OCR  (3-layer strategy)
# ═══════════════════════════════════════════════════
print('\n── Plate Detection + OCR ──')

plate_text, plate_bbox = read_plate_full_image(reader, frame, plate_model)
print(f'  Result : {plate_text}')
if plate_bbox:
    print(f'  Bbox   : {plate_bbox}')
    px1, py1, px2, py2 = plate_bbox
    cv2.rectangle(annotated, (px1, py1), (px2, py2), (0, 165, 255), 2)
    cv2.putText(annotated, plate_text,
                (px1, max(py1 - 8, 14)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)

# ═══════════════════════════════════════════════════
# DECISION OVERLAY
# ═══════════════════════════════════════════════════
print('\n── Decision ──')
bottom_bar_y = max(h_img - 80, 10)
cv2.rectangle(annotated, (0, bottom_bar_y - 10), (w_img, h_img), (0, 0, 0), -1)

if no_helmet_found:
    cv2.putText(annotated, 'CHALLAN ISSUED',
                (10, bottom_bar_y + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
    cv2.putText(annotated, f'Plate: {plate_text}  |  Conf: {no_helmet_conf:.0%}',
                (10, bottom_bar_y + 52),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    print(f'  🚨 CHALLAN ISSUED')
    print(f'     Violation : No Helmet  ({no_helmet_conf:.0%})')
    print(f'     Plate     : {plate_text}')
else:
    cv2.putText(annotated, 'NO VIOLATION DETECTED',
                (10, bottom_bar_y + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 0), 2)
    print('  ✅ No violation detected')

cv2.imwrite(OUTPUT_PATH, annotated)
print(f'\nSaved: {OUTPUT_PATH}')

# open result
try:
    os.startfile(OUTPUT_PATH)
except Exception:
    pass
