"""
OCR module — optimised for CPU speed.
Strategy:
  1. Plate model crop  (single pass, imgsz=640 only)
  2. Bottom-band OCR   (one band, one scale, one variant)
No fallback to full-image OCR — too slow on CPU.
"""
import cv2
import numpy as np


def enhance(img):
    lab     = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe   = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(4, 4))
    l       = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def _ocr_crop(reader, crop, min_scale=3, target_w=180):
    """
    Run OCR on one crop only.
    Upscale so width ≥ target_w, cap at 6x.
    Returns best (text, conf) or ('UNREADABLE', 0).
    """
    if crop is None or crop.size == 0:
        return 'UNREADABLE', 0.0

    h, w = crop.shape[:2]
    if w < 12 or h < 5:
        return 'UNREADABLE', 0.0

    scale = min(6, max(min_scale, int(np.ceil(target_w / w))))
    big   = cv2.resize(crop, None, fx=scale, fy=scale,
                       interpolation=cv2.INTER_CUBIC)
    big   = enhance(big)

    # Only one variant: enhanced color (fastest, usually best)
    results = reader.readtext(big, paragraph=False)
    best_text, best_conf = '', 0.0
    for _, text, conf in results:
        clean = ''.join(c for c in text.upper() if c.isalnum() or c == '-')
        if len(clean) >= 3 and conf > best_conf:
            best_text, best_conf = clean, conf

    return (best_text, best_conf) if best_text else ('UNREADABLE', 0.0)


def read_plate_full_image(reader, frame, plate_model):
    """
    Fast 2-layer plate reading:
      Layer 1 — plate model crop (imgsz=640, conf=0.01)
      Layer 2 — single bottom-band OCR (bottom 40%, scale 3x, color only)

    Returns (plate_text: str, plate_bbox: [x1,y1,x2,y2] or None)
    """
    h, w  = frame.shape[:2]
    bbox  = None

    # ── Layer 1: plate model (single pass only) ───────────────────────
    p_res = plate_model(frame, conf=0.01, imgsz=640, verbose=False)[0]
    if p_res.boxes:
        best_box = max(p_res.boxes, key=lambda b: float(b.conf[0]))
        px1, py1, px2, py2 = map(int, best_box.xyxy[0])

        pad_x = max(10, int((px2 - px1) * 0.25))
        pad_y = max(6,  int((py2 - py1) * 0.25))
        cx1 = max(0, px1 - pad_x); cy1 = max(0, py1 - pad_y)
        cx2 = min(w, px2 + pad_x); cy2 = min(h, py2 + pad_y)
        crop = frame[cy1:cy2, cx1:cx2]

        text, conf = _ocr_crop(reader, crop)
        bbox = [px1, py1, px2, py2]
        if text != 'UNREADABLE':
            return text, bbox

    # ── Layer 2: single bottom-band OCR ──────────────────────────────
    # Only bottom 40%, scale 3x, one variant — ~2-4s on CPU
    band = frame[int(h * 0.60):, :]
    if band.size > 0:
        big  = cv2.resize(band, None, fx=3, fy=3,
                          interpolation=cv2.INTER_CUBIC)
        big  = enhance(big)
        results = reader.readtext(big, paragraph=False)
        candidates = []
        for _, text, conf in results:
            clean = ''.join(c for c in text.upper() if c.isalnum() or c == '-')
            has_digit  = any(c.isdigit() for c in clean)
            has_letter = any(c.isalpha() for c in clean)
            if has_digit and has_letter and 4 <= len(clean) <= 12 and conf >= 0.20:
                candidates.append((clean, conf))
        if candidates:
            candidates.sort(key=lambda x: x[1], reverse=True)
            return candidates[0][0], bbox

    return 'UNREADABLE', bbox


def read_plate_from_crop(reader, crop):
    """Standalone crop reader — used by pipeline.py."""
    text, _ = _ocr_crop(reader, crop)
    return text


class PlateReader:
    """Legacy wrapper for pipeline.py compatibility."""

    def __init__(self, langs=None):
        import easyocr
        self.reader = easyocr.Reader(langs or ['en'], gpu=False)

    def read(self, plate_crop):
        text = read_plate_from_crop(self.reader, plate_crop)
        conf = 0.0 if text == 'UNREADABLE' else 0.8
        return text, conf
