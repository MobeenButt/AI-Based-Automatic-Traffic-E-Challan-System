"""
Number Plate Reader
-------------------
Reads plate number from any image — bike photo, CCTV frame, anything.

Usage:
    python read_plate.py                        # all images in tests/
    python read_plate.py myimage.jpg            # single image
    python read_plate.py img1.jpg img2.jpg      # multiple
"""

import os, sys, cv2, easyocr, numpy as np, re
from ultralytics import YOLO

BASE        = os.path.dirname(os.path.abspath(__file__))
PLATE_MODEL = os.path.join(BASE, 'models', 'plate_detection', 'best.pt')
OUTPUT_DIR  = os.path.join(BASE, 'output', 'plate_results')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Character correction maps ─────────────────────────────────────────────────
# Pakistani plates: format is  ABC-1234  or  ABC 1234  (3 letters + 4 digits)
# OCR confuses these characters depending on context (letter zone vs digit zone)

# When we KNOW a character is in the LETTER part → fix digit-like chars
DIGIT_TO_LETTER = str.maketrans('0125689', 'OIZSBGB')

# When we KNOW a character is in the DIGIT part → fix letter-like chars
LETTER_TO_DIGIT = str.maketrans('OIZSBGDQUA', '0125860094')

# General single-char confusions that apply everywhere
GENERAL_FIX = {
    'Z': 'Z',   # keep — Z is a valid letter on Pak plates
}

def fix_plate_text(raw: str) -> str:
    """
    Apply positional correction to a raw plate string.
    Pakistani format: 3 letters + 4 digits  e.g. AUZ-3086
    """
    # keep only alphanumeric + hyphen/space
    chars = [c for c in raw.upper() if c.isalnum() or c in '-. ']
    text  = ''.join(chars).strip()
    if not text:
        return ''

    # split on separator
    parts = re.split(r'[-\s\.]+', text)
    parts = [p for p in parts if p]

    # --- Case 1: two parts already separated  e.g. ['BFS', '1225'] ---
    if len(parts) == 2:
        left, right = parts
        left_alpha  = sum(c.isalpha() for c in left)
        right_digit = sum(c.isdigit() for c in right)
        left_digit  = sum(c.isdigit() for c in left)
        right_alpha = sum(c.isalpha() for c in right)

        # swap if right looks more like letters and left like digits
        if right_alpha > left_alpha and left_digit > right_digit:
            left, right = right, left

        fixed_left  = left.translate(DIGIT_TO_LETTER)
        fixed_right = right.translate(LETTER_TO_DIGIT)
        return f'{fixed_left}-{fixed_right}'

    # --- Case 2: single run 'AUZ3086' or 'BFS1225' ---
    if len(parts) == 1:
        s = parts[0]
        # Pakistani: 3 letters + 4 digits is the most common format
        # Try split points 2,3,4 — prefer the split where left=all-alpha, right=all-digit
        best_split = None
        best_score = -1
        for i in range(2, min(6, len(s))):
            l_part = s[:i]
            r_part = s[i:]
            if not r_part:
                continue
            # count how "letter-like" left is and "digit-like" right is
            l_score = sum(1 for c in l_part if c.isalpha() or c in '0125689OIZSBGB')
            r_score = sum(1 for c in r_part if c.isdigit() or c in 'OIZSBGDQUA')
            # bonus for clean splits (all letters left / all digits right)
            clean_bonus = (2 if all(c.isalpha() for c in l_part) else 0) + \
                          (2 if all(c.isdigit() for c in r_part) else 0)
            score = l_score + r_score + clean_bonus
            if score > best_score:
                best_score = score
                best_split = i

        if best_split and best_split < len(s):
            left  = s[:best_split].translate(DIGIT_TO_LETTER)
            right = s[best_split:].translate(LETTER_TO_DIGIT)
            return f'{left}-{right}'
        return s

    # --- Case 3: 3+ parts — pick the two most relevant ones ---
    # Sort: letter-dominant part first, digit-dominant part second
    letter_parts = sorted([p for p in parts if sum(c.isalpha() for c in p) >= sum(c.isdigit() for c in p)],
                          key=len, reverse=True)
    digit_parts  = sorted([p for p in parts if sum(c.isdigit() for c in p) >  sum(c.isalpha() for c in p)],
                          key=len, reverse=True)

    if letter_parts and digit_parts:
        left  = letter_parts[0].translate(DIGIT_TO_LETTER)
        right = digit_parts[0].translate(LETTER_TO_DIGIT)
        # sanity check: left ≤ 4 chars, right ≤ 5 chars (typical plate format)
        if len(left) <= 4 and len(right) <= 5:
            return f'{left}-{right}'

    # last resort: join all and return
    return ''.join(parts)


def enhance(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(4,4)).apply(l)
    return cv2.cvtColor(cv2.merge((l,a,b)), cv2.COLOR_LAB2BGR)


def ocr_crop(reader, crop, scale=4):
    """
    Run OCR on a single crop.
    Returns (plate_text, confidence) — combining ALL detected text boxes
    sorted by x-position (left to right) so we get the full plate.
    """
    if crop is None or crop.size == 0:
        return '', 0.0

    ch, cw = crop.shape[:2]
    if cw < 10 or ch < 4:
        return '', 0.0

    # adaptive scale — want ~240px wide
    scale = min(8, max(scale, int(np.ceil(240 / cw))))
    big   = cv2.resize(crop, None, fx=scale, fy=scale,
                       interpolation=cv2.INTER_CUBIC)
    big   = enhance(big)

    detections = reader.readtext(big, paragraph=False)
    if not detections:
        return '', 0.0

    # sort boxes left-to-right by x coordinate
    detections.sort(key=lambda d: d[0][0][0])

    # join all text fragments (this is the key fix — get letters + numbers)
    all_text  = ' '.join(d[1] for d in detections)
    avg_conf  = float(np.mean([d[2] for d in detections]))

    fixed = fix_plate_text(all_text)
    return fixed, avg_conf


def read_plate(reader, plate_model, frame):
    """
    Read plate from a frame.
    Returns dict: plate, confidence, method, bbox, raw_ocr
    """
    h, w = frame.shape[:2]
    result = {'plate':'UNREADABLE', 'confidence':0.0,
              'method':'none', 'bbox':None, 'raw_ocr':''}

    # ── Step 1: plate model crop ──────────────────────────────────────
    det = plate_model(frame, conf=0.01, imgsz=1280, verbose=False)[0]

    if det.boxes:
        boxes = sorted(det.boxes, key=lambda b: float(b.conf[0]), reverse=True)
        for box in boxes:
            px1,py1,px2,py2 = map(int, box.xyxy[0])
            mconf = float(box.conf[0])

            # skip very low confidence detections — likely false positives
            if mconf < 0.05:
                continue

            pad_x = max(14, int((px2-px1)*0.30))
            pad_y = max(10, int((py2-py1)*0.30))
            crop  = frame[max(0,py1-pad_y):min(h,py2+pad_y),
                          max(0,px1-pad_x):min(w,px2+pad_x)]
            if crop.size == 0:
                continue

            text, conf = ocr_crop(reader, crop)
            result['bbox'] = [px1,py1,px2,py2]

            if text and text != 'UNREADABLE':
                result.update(plate=text, confidence=round(conf,3),
                              method=f'model ({mconf:.2f})')
                return result

    # ── Step 2: bottom-band OCR ───────────────────────────────────────
    band = frame[int(h*0.55):, :]
    if band.size == 0:
        return result

    bh, bw = band.shape[:2]
    rw     = min(bw, 800)
    band_r = cv2.resize(band, (rw, max(1,int(bh*rw/bw))),
                        interpolation=cv2.INTER_AREA)
    band_r = enhance(band_r)

    detections = reader.readtext(band_r, paragraph=False)
    if not detections:
        return result

    # sort left-to-right, join all fragments
    detections.sort(key=lambda d: d[0][0][0])
    all_text  = ' '.join(d[1] for d in detections)
    avg_conf  = float(np.mean([d[2] for d in detections]))

    fixed = fix_plate_text(all_text)
    if fixed:
        # verify it has both letters and digits
        has_d = any(c.isdigit() for c in fixed)
        has_l = any(c.isalpha() for c in fixed)
        if has_d and has_l and len(fixed) >= 5:
            result.update(plate=fixed, confidence=round(avg_conf,3),
                          method='bottom_band')

    return result


def annotate_and_save(frame, res, img_name):
    out  = frame.copy()
    h, w = out.shape[:2]

    if res['bbox']:
        px1,py1,px2,py2 = res['bbox']
        cv2.rectangle(out,(px1,py1),(px2,py2),(0,165,255),3)
        cv2.putText(out, res['plate'],
                    (px1, max(py1-10,20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,165,255), 2)

    bar_y = max(h-68, 5)
    cv2.rectangle(out,(0,bar_y-6),(w,h),(0,0,0),-1)
    color = (0,255,80) if res['plate'] != 'UNREADABLE' else (0,60,255)
    cv2.putText(out, f"Plate: {res['plate']}",
                (10, bar_y+22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    cv2.putText(out,
                f"Conf: {res['confidence']:.0%}   {res['method']}",
                (10, bar_y+52),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180,180,180), 1)

    out_path = os.path.join(OUTPUT_DIR, f"plate_{img_name}")
    cv2.imwrite(out_path, out)
    return out_path


def process_images(image_paths):
    print("Loading plate model...")
    model  = YOLO(PLATE_MODEL)
    print("Loading EasyOCR  (CPU — first load ~10s)...")
    reader = easyocr.Reader(['en'], gpu=False, verbose=False)
    print("Ready.\n")

    print(f"  {'Image':<42} {'Plate':<16} {'Conf':>5}")
    print("  " + "─"*72)

    results = []
    for imgp in image_paths:
        if not os.path.exists(imgp):
            print(f"  SKIP  {imgp}")
            continue
        frame = cv2.imread(imgp)
        if frame is None:
            print(f"  SKIP  {imgp}")
            continue

        res      = read_plate(reader, model, frame)
        img_name = os.path.basename(imgp)
        out_path = annotate_and_save(frame, res, img_name)

        tag  = "✅" if res['plate'] != 'UNREADABLE' else "❌"
        name = img_name[:40]
        print(f"  {tag}  {name:<40}  {res['plate']:<16}  "
              f"{res['confidence']:>4.0%}  {res['method']}")
        results.append({**res, 'image':imgp, 'output':out_path})

    readable = sum(1 for r in results if r['plate'] != 'UNREADABLE')
    print(f"\n  {'─'*72}")
    print(f"  Done — {readable}/{len(results)} plates read.")
    print(f"  Saved to: {OUTPUT_DIR}\n")
    try:
        os.startfile(OUTPUT_DIR)
    except Exception:
        pass
    return results


if __name__ == '__main__':
    if len(sys.argv) > 1:
        images = sys.argv[1:]
    else:
        tests_dir = os.path.join(BASE, 'tests')
        images = sorted([
            os.path.join(tests_dir, f)
            for f in os.listdir(tests_dir)
            if f.lower().endswith(('.jpg','.jpeg','.png','.bmp','.webp'))
        ])
        if not images:
            print(f"No images found in {tests_dir}")
            sys.exit(1)

    process_images(images)
