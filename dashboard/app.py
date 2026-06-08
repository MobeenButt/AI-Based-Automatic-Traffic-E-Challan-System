"""
E-Challan Dashboard  —  fast CPU-optimised version
Run: python run_dashboard.py
"""

import sqlite3, os, cv2, json, time, uuid, base64
import numpy as np
import easyocr
from datetime import datetime
from flask import (Flask, render_template, redirect, url_for,
                   send_from_directory, jsonify, request,
                   Response, stream_with_context)
from werkzeug.utils import secure_filename

# ── project root (walk up until models/ is found) ────────────────────────────
def _find_root():
    c = os.path.dirname(os.path.abspath(__file__))
    for _ in range(4):
        if os.path.isdir(os.path.join(c, "models")):
            return c
        c = os.path.dirname(c)
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BASE_DIR          = _find_root()
DB_PATH           = os.path.join(BASE_DIR, "output", "challan.db")
EVIDENCE_DIR      = os.path.join(BASE_DIR, "output", "evidence")
UPLOAD_DIR        = os.path.join(BASE_DIR, "output", "uploads")
HELMET_MODEL_PATH = os.path.join(BASE_DIR, "models", "helmet_detection", "best.pt")
PLATE_MODEL_PATH  = os.path.join(BASE_DIR, "models", "plate_detection",  "best.pt")

ALLOWED_IMG = {'jpg','jpeg','png','bmp','webp'}
ALLOWED_VID = {'mp4','avi','mov','mkv','webm'}

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024

os.makedirs(EVIDENCE_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR,   exist_ok=True)

# ── lazy model cache ──────────────────────────────────────────────────────────
_helmet_model = None
_plate_model  = None
_ocr_reader   = None

def get_models():
    global _helmet_model, _plate_model, _ocr_reader
    from ultralytics import YOLO
    if _helmet_model is None:
        if not os.path.exists(HELMET_MODEL_PATH):
            raise FileNotFoundError(f"Helmet model not found: {HELMET_MODEL_PATH}")
        _helmet_model = YOLO(HELMET_MODEL_PATH)
    if _plate_model is None:
        if not os.path.exists(PLATE_MODEL_PATH):
            raise FileNotFoundError(f"Plate model not found: {PLATE_MODEL_PATH}")
        _plate_model = YOLO(PLATE_MODEL_PATH)
    if _ocr_reader is None:
        _ocr_reader = easyocr.Reader(['en'], gpu=False)
    return _helmet_model, _plate_model, _ocr_reader

# ── db helpers ────────────────────────────────────────────────────────────────
def get_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("""CREATE TABLE IF NOT EXISTS challans (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        track_id INTEGER, plate TEXT, violation TEXT,
        confidence REAL, timestamp TEXT,
        evidence_path TEXT, status TEXT DEFAULT 'pending'
    )""")
    conn.commit()
    return conn

def get_stats(conn):
    r = conn.execute("""SELECT COUNT(*) AS total,
        SUM(CASE WHEN status='pending'  THEN 1 ELSE 0 END) AS pending,
        SUM(CASE WHEN status='approved' THEN 1 ELSE 0 END) AS approved,
        SUM(CASE WHEN status='rejected' THEN 1 ELSE 0 END) AS rejected
        FROM challans""").fetchone()
    return dict(r)

def save_challan(conn, track_id, plate, conf, ts, fname):
    cur = conn.execute(
        "INSERT INTO challans (track_id,plate,violation,confidence,timestamp,"
        "evidence_path,status) VALUES (?,?,?,?,?,?,'pending')",
        (track_id, plate, "No Helmet", round(float(conf),4), ts, fname))
    conn.commit()
    return cur.lastrowid

# ═══════════════════════════════════════════════════════════════════════════════
# DETECTION  —  single passes, proper plate reading, full annotation panel
# ═══════════════════════════════════════════════════════════════════════════════
import re

# Character correction — Pakistani plate format: 3 letters + 4 digits
_D2L = str.maketrans('0125689', 'OIZSBGB')   # digit-lookalikes → letters
_L2D = str.maketrans('OIZSBGDQUA', '0125860094')  # letter-lookalikes → digits

def _fix_plate(raw: str) -> str:
    """Correct OCR character confusion for Pakistani plate format."""
    chars = [c for c in raw.upper() if c.isalnum() or c in '-. ']
    text  = ''.join(chars).strip()
    if not text:
        return ''
    parts = [p for p in re.split(r'[-\s\.]+', text) if p]

    if len(parts) == 2:
        left, right = parts
        # swap if they look reversed
        if (sum(c.isdigit() for c in left) > sum(c.isalpha() for c in left) and
                sum(c.isalpha() for c in right) > sum(c.isdigit() for c in right)):
            left, right = right, left
        return f'{left.translate(_D2L)}-{right.translate(_L2D)}'

    if len(parts) == 1:
        s = parts[0]
        best_i, best_score = 3, -1
        for i in range(2, min(6, len(s))):
            lp, rp = s[:i], s[i:]
            if not rp: continue
            score  = (2 if all(c.isalpha() for c in lp) else 0) + \
                     (2 if all(c.isdigit() for c in rp) else 0) + \
                     sum(c.isalpha() for c in lp) + sum(c.isdigit() for c in rp)
            if score > best_score:
                best_score, best_i = score, i
        return f'{s[:best_i].translate(_D2L)}-{s[best_i:].translate(_L2D)}'

    lp = sorted([p for p in parts if sum(c.isalpha() for c in p) >= sum(c.isdigit() for c in p)], key=len, reverse=True)
    dp = sorted([p for p in parts if sum(c.isdigit() for c in p) >  sum(c.isalpha() for c in p)], key=len, reverse=True)
    if lp and dp and len(lp[0]) <= 4 and len(dp[0]) <= 5:
        return f'{lp[0].translate(_D2L)}-{dp[0].translate(_L2D)}'
    return ''.join(parts)


def _enhance(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(4,4)).apply(l)
    return cv2.cvtColor(cv2.merge((l,a,b)), cv2.COLOR_LAB2BGR)


def _ocr_crop(reader, crop):
    """OCR one crop — join all boxes left-to-right, apply plate correction."""
    if crop is None or crop.size == 0:
        return '', 0.0
    ch, cw = crop.shape[:2]
    if cw < 10 or ch < 4:
        return '', 0.0
    scale = min(8, max(3, int(np.ceil(240 / cw))))
    big   = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    big   = _enhance(big)
    dets  = reader.readtext(big, paragraph=False)
    if not dets:
        return '', 0.0
    dets.sort(key=lambda d: d[0][0][0])           # left-to-right
    all_text = ' '.join(d[1] for d in dets)
    avg_conf = float(np.mean([d[2] for d in dets]))
    fixed    = _fix_plate(all_text)
    return fixed, avg_conf


def _read_plate(reader, frame, plate_model):
    """
    Always-run plate reading: model crop first, bottom-band fallback.
    Returns (plate_text, bbox_or_None, confidence)
    """
    h, w = frame.shape[:2]
    bbox = None

    # Layer 1: plate model (single 640 pass)
    p_res = plate_model(frame, conf=0.01, imgsz=640, verbose=False)[0]
    if p_res.boxes:
        best = max(p_res.boxes, key=lambda b: float(b.conf[0]))
        mconf = float(best.conf[0])
        if mconf >= 0.05:
            px1,py1,px2,py2 = map(int, best.xyxy[0])
            pad_x = max(12, int((px2-px1)*0.28))
            pad_y = max(8,  int((py2-py1)*0.28))
            crop  = frame[max(0,py1-pad_y):min(h,py2+pad_y),
                          max(0,px1-pad_x):min(w,px2+pad_x)]
            bbox  = [px1,py1,px2,py2]
            text, conf = _ocr_crop(reader, crop)
            if text:
                return text, bbox, round(conf,3)

    # Layer 2: bottom-band OCR
    band = frame[int(h*0.58):, :]
    if band.size == 0:
        return 'UNREADABLE', bbox, 0.0
    bh, bw  = band.shape[:2]
    rw      = min(bw, 700)
    small   = cv2.resize(band, (rw, max(1,int(bh*rw/bw))), interpolation=cv2.INTER_AREA)
    small   = _enhance(small)
    dets    = reader.readtext(small, paragraph=False)
    if dets:
        dets.sort(key=lambda d: d[0][0][0])
        all_text = ' '.join(d[1] for d in dets)
        avg_conf = float(np.mean([d[2] for d in dets]))
        fixed    = _fix_plate(all_text)
        has_d    = any(c.isdigit() for c in fixed)
        has_l    = any(c.isalpha() for c in fixed)
        if fixed and has_d and has_l and len(fixed) >= 5:
            return fixed, bbox, round(avg_conf,3)

    return 'UNREADABLE', bbox, 0.0


def _draw_info_panel(img, helmet_label, helmet_conf, plate_text,
                     plate_conf, is_violation):
    """
    Draw a clean info panel on the RIGHT side of the image.
    Returns annotated copy.
    """
    out    = img.copy()
    h, w   = out.shape[:2]

    # panel width = 30% of image, min 200px
    pw     = max(200, int(w * 0.30))
    panel  = np.zeros((h, pw, 3), dtype=np.uint8)
    panel[:] = (20, 20, 30)   # dark background

    # header bar
    hdr_color = (0,50,180) if is_violation else (0,120,30)
    cv2.rectangle(panel, (0,0), (pw, 52), hdr_color, -1)
    title = 'VIOLATION' if is_violation else 'NO VIOLATION'
    cv2.putText(panel, title, (8, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255,255,255), 2)

    # separator
    cv2.line(panel, (0,53),(pw,53),(80,80,80),1)

    # info rows
    rows = [
        ('Helmet',  helmet_label, (0,220,0) if helmet_label=='Helmet' else (0,80,255)),
        ('Conf',    f'{helmet_conf:.0%}',  (200,200,200)),
        ('',        '',                    (0,0,0)),
        ('Plate',   plate_text,            (0,180,255)),
        ('P.Conf',  f'{plate_conf:.0%}',   (200,200,200)),
    ]
    y = 80
    for label, value, color in rows:
        if not label:
            cv2.line(panel,(0,y),(pw,y),(60,60,60),1)
            y += 10
            continue
        cv2.putText(panel, f'{label}:', (8, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (140,140,140), 1)
        cv2.putText(panel, value, (8, y+22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2)
        y += 52

    # timestamp
    ts = datetime.now().strftime('%Y-%m-%d  %H:%M:%S')
    cv2.putText(panel, ts, (8, h-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (100,100,100), 1)

    # combine
    result = np.hstack([out, panel])
    return result


def run_detection_on_frame(frame, helmet_model, plate_model, reader,
                            helmet_conf=0.15):
    """
    Full detection on one frame:
    - helmet detection (single 640 pass)
    - plate detection (always runs, single 640 pass + OCR)
    - info panel drawn on right side
    Returns (annotated_frame, detections_list)
    """
    h_img, w_img = frame.shape[:2]
    detections   = []

    # ── Helmet detection ──────────────────────────────────────────────
    res = helmet_model(frame, conf=helmet_conf, imgsz=640, verbose=False)[0]

    helmet_boxes    = []   # (x1,y1,x2,y2,conf,label)
    no_helmet_conf  = 0.0
    helmet_conf_max = 0.0

    for box in res.boxes:
        cls   = int(box.cls[0])
        label = helmet_model.names[cls]
        conf  = float(box.conf[0])
        x1,y1,x2,y2 = map(int, box.xyxy[0])
        helmet_boxes.append((x1,y1,x2,y2,conf,label,cls))
        if cls == 1:
            no_helmet_conf  = max(no_helmet_conf, conf)
        else:
            helmet_conf_max = max(helmet_conf_max, conf)

    is_violation = bool(helmet_boxes) and any(b[6]==1 for b in helmet_boxes)
    # conflict: if helmet clearly beats no_helmet, suppress violation
    if is_violation and helmet_conf_max > no_helmet_conf * 1.15:
        is_violation = False

    # ── Plate detection — ALWAYS run ──────────────────────────────────
    plate_text, plate_bbox, plate_conf = _read_plate(reader, frame, plate_model)

    # ── Draw on frame ─────────────────────────────────────────────────
    annotated = frame.copy()

    # draw helmet boxes
    for (x1,y1,x2,y2,conf,label,cls) in helmet_boxes:
        color = (0,200,0) if cls == 0 else (0,0,255)
        cv2.rectangle(annotated,(x1,y1),(x2,y2),color,2)
        cv2.putText(annotated, f'{label} {conf:.0%}',
                    (x1, max(y1-8,14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2)

    # draw plate box
    if plate_bbox:
        px1,py1,px2,py2 = plate_bbox
        cv2.rectangle(annotated,(px1,py1),(px2,py2),(0,165,255),2)
        cv2.putText(annotated, plate_text,
                    (px1, max(py1-8,14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,165,255), 2)

    # determine labels for panel
    if helmet_boxes:
        dominant = max(helmet_boxes, key=lambda b: b[4])
        h_label  = 'No Helmet' if dominant[6]==1 else 'Helmet'
        h_conf   = dominant[4]
    else:
        h_label, h_conf = 'Not detected', 0.0

    # draw info panel on right
    annotated = _draw_info_panel(annotated, h_label, h_conf,
                                  plate_text, plate_conf, is_violation)

    # build detections list
    for (x1,y1,x2,y2,conf,label,cls) in helmet_boxes:
        if cls == 1:   # only violations go to DB
            detections.append({
                'label':        'no_helmet',
                'conf':         round(conf, 4),
                'bbox':         [x1,y1,x2,y2],
                'plate_text':   plate_text,
                'plate_conf':   plate_conf,
                'plate_bbox':   plate_bbox,
                'is_violation': True,
            })
        elif not is_violation and cls == 0:
            detections.append({
                'label':        'helmet',
                'conf':         round(conf, 4),
                'bbox':         [x1,y1,x2,y2],
                'plate_text':   plate_text,
                'plate_conf':   plate_conf,
                'plate_bbox':   plate_bbox,
                'is_violation': False,
            })

    if not helmet_boxes:
        detections.append({
            'label':'not_detected','conf':0.0,'bbox':None,
            'plate_text':plate_text,'plate_conf':plate_conf,
            'plate_bbox':plate_bbox,'is_violation':False,
        })

    return annotated, detections


def _save_evidence(annotated, plate_text, conf, track_id):
    ts     = datetime.now()
    ts_str = ts.strftime('%Y-%m-%d %H:%M:%S')
    fname  = f"violation_{track_id}_{ts.strftime('%Y%m%d_%H%M%S')}.jpg"
    cv2.imwrite(os.path.join(EVIDENCE_DIR, fname), annotated)
    return fname, ts_str


def _allowed(filename, exts):
    return '.' in filename and filename.rsplit('.',1)[1].lower() in exts

# ── routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    conn     = get_db()
    challans = conn.execute("SELECT * FROM challans ORDER BY id DESC").fetchall()
    summary  = get_stats(conn)
    conn.close()
    models_ok = (os.path.exists(HELMET_MODEL_PATH) and
                 os.path.exists(PLATE_MODEL_PATH))
    return render_template("index.html", challans=challans,
                           stats=summary, models_ok=models_ok)

@app.route("/approve/<int:challan_id>")
def approve(challan_id):
    conn = get_db()
    conn.execute("UPDATE challans SET status='approved' WHERE id=?", (challan_id,))
    conn.commit(); conn.close()
    return redirect(url_for("index"))

@app.route("/reject/<int:challan_id>")
def reject(challan_id):
    conn = get_db()
    conn.execute("UPDATE challans SET status='rejected' WHERE id=?", (challan_id,))
    conn.commit(); conn.close()
    return redirect(url_for("index"))

@app.route("/delete/<int:challan_id>")
def delete(challan_id):
    conn = get_db()
    conn.execute("DELETE FROM challans WHERE id=?", (challan_id,))
    conn.commit(); conn.close()
    return redirect(url_for("index"))

@app.route("/evidence/<path:filename>")
def evidence_image(filename):
    return send_from_directory(EVIDENCE_DIR, os.path.basename(filename))

@app.route("/api/stats")
def api_stats():
    conn = get_db(); s = get_stats(conn); conn.close()
    return jsonify(s)

# ── PDF challan ───────────────────────────────────────────────────────────────
CHALLAN_AMOUNT = 2000   # PKR

@app.route("/challan/pdf/<int:challan_id>")
def challan_pdf(challan_id):
    conn = get_db()
    row  = conn.execute("SELECT * FROM challans WHERE id=?",
                        (challan_id,)).fetchone()
    conn.close()
    if row is None:
        return "Challan not found", 404

    from io import BytesIO
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.units import cm
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                    Table, TableStyle, Image as RLImage,
                                    HRFlowable)
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT

    buf  = BytesIO()
    doc  = SimpleDocTemplate(buf, pagesize=A4,
                              topMargin=1.5*cm, bottomMargin=1.5*cm,
                              leftMargin=2*cm,  rightMargin=2*cm)

    W, H = A4
    styles = getSampleStyleSheet()

    # ── custom styles ────────────────────────────────────────────────
    def sty(name, **kw):
        s = ParagraphStyle(name, **kw)
        return s

    s_title  = sty('title',  fontName='Helvetica-Bold',   fontSize=20,
                   textColor=colors.HexColor('#c0392b'), alignment=TA_CENTER,
                   spaceAfter=2)
    s_sub    = sty('sub',    fontName='Helvetica',         fontSize=10,
                   textColor=colors.HexColor('#555555'), alignment=TA_CENTER,
                   spaceAfter=4)
    s_head2  = sty('head2',  fontName='Helvetica-Bold',   fontSize=12,
                   textColor=colors.HexColor('#2c3e50'),  spaceBefore=10,
                   spaceAfter=4)
    s_label  = sty('lbl',    fontName='Helvetica-Bold',   fontSize=9,
                   textColor=colors.HexColor('#7f8c8d'))
    s_value  = sty('val',    fontName='Helvetica',         fontSize=11,
                   textColor=colors.HexColor('#2c3e50'))
    s_amount = sty('amt',    fontName='Helvetica-Bold',   fontSize=28,
                   textColor=colors.HexColor('#c0392b'), alignment=TA_CENTER,
                   spaceBefore=6, spaceAfter=6)
    s_footer = sty('ftr',    fontName='Helvetica-Oblique', fontSize=8,
                   textColor=colors.grey, alignment=TA_CENTER)
    s_warn   = sty('warn',   fontName='Helvetica-Bold',   fontSize=9,
                   textColor=colors.HexColor('#c0392b'), alignment=TA_CENTER)

    # ── helpers ──────────────────────────────────────────────────────
    def field_table(pairs):
        """Two-column label/value table."""
        data   = [[Paragraph(lbl, s_label), Paragraph(val, s_value)]
                  for lbl, val in pairs]
        t = Table(data, colWidths=[4.5*cm, 12*cm])
        t.setStyle(TableStyle([
            ('VALIGN',      (0,0),(-1,-1), 'MIDDLE'),
            ('BOTTOMPADDING',(0,0),(-1,-1), 6),
            ('TOPPADDING',  (0,0),(-1,-1), 4),
            ('LINEBELOW',   (0,0),(-1,-1), 0.3, colors.HexColor('#ecf0f1')),
            ('BACKGROUND',  (0,0),(0,-1),  colors.HexColor('#f8f9fa')),
        ]))
        return t

    # ── build story ──────────────────────────────────────────────────
    story = []

    # header band
    hdr_data = [[
        Paragraph('GOVERNMENT OF PAKISTAN', sty('g', fontName='Helvetica-Bold',
                   fontSize=9, textColor=colors.white, alignment=TA_LEFT)),
        Paragraph('E-CHALLAN NOTICE', sty('e', fontName='Helvetica-Bold',
                   fontSize=9, textColor=colors.white, alignment=TA_RIGHT)),
    ]]
    hdr_t = Table(hdr_data, colWidths=[(W-4*cm)*0.5]*2)
    hdr_t.setStyle(TableStyle([
        ('BACKGROUND', (0,0),(-1,-1), colors.HexColor('#c0392b')),
        ('TOPPADDING',  (0,0),(-1,-1), 8),
        ('BOTTOMPADDING',(0,0),(-1,-1),8),
        ('LEFTPADDING', (0,0),(-1,-1),10),
        ('RIGHTPADDING',(0,0),(-1,-1),10),
    ]))
    story.append(hdr_t)
    story.append(Spacer(1, 8))

    story.append(Paragraph('TRAFFIC VIOLATION E-CHALLAN', s_title))
    story.append(Paragraph(
        'Issued by Automated AI Traffic Enforcement System', s_sub))
    story.append(HRFlowable(width='100%', thickness=1.5,
                             color=colors.HexColor('#c0392b'), spaceAfter=8))

    # challan info
    story.append(Paragraph('CHALLAN DETAILS', s_head2))
    challan_no = f'PKT-{row["id"]:06d}'
    story.append(field_table([
        ('Challan No.',  challan_no),
        ('Issue Date',   row['timestamp'] or '—'),
        ('Violation',    row['violation'] or 'No Helmet'),
        ('Status',       (row['status'] or 'pending').upper()),
    ]))

    story.append(Spacer(1, 10))
    story.append(Paragraph('VEHICLE DETAILS', s_head2))
    story.append(field_table([
        ('Number Plate',  row['plate'] or 'UNREADABLE'),
        ('Vehicle Type',  'Motorcycle / Two-Wheeler'),
        ('Detection Conf',f"{row['confidence']*100:.1f}%"),
    ]))

    # amount box
    story.append(Spacer(1, 14))
    amt_data = [[
        Paragraph('FINE AMOUNT', sty('al', fontName='Helvetica-Bold',
                   fontSize=10, textColor=colors.white, alignment=TA_CENTER)),
    ],[
        Paragraph(f'PKR {CHALLAN_AMOUNT:,}', sty('av', fontName='Helvetica-Bold',
                   fontSize=32, textColor=colors.white, alignment=TA_CENTER)),
    ],[
        Paragraph('Pakistani Rupees Two Thousand Only',
                   sty('aw', fontName='Helvetica-Oblique', fontSize=9,
                       textColor=colors.HexColor('#ffeaa7'), alignment=TA_CENTER)),
    ]]
    amt_t = Table(amt_data, colWidths=[W-4*cm])
    amt_t.setStyle(TableStyle([
        ('BACKGROUND',    (0,0),(-1,-1), colors.HexColor('#c0392b')),
        ('TOPPADDING',    (0,0),(-1,-1), 10),
        ('BOTTOMPADDING', (0,0),(-1,-1), 10),
        ('ROUNDEDCORNERS',(0,0),(-1,-1), [6,6,6,6]),
    ]))
    story.append(amt_t)
    story.append(Spacer(1, 14))

    # payment info
    story.append(Paragraph('PAYMENT INSTRUCTIONS', s_head2))
    story.append(field_table([
        ('Due Date',     'Within 15 days of issue date'),
        ('Pay Via',      'HBL / UBL / MCB branch  |  Easypaisa  |  JazzCash'),
        ('Reference No.',challan_no),
        ('Account',      'Punjab Traffic Police — Govt. of Pakistan'),
    ]))

    # evidence image
    ev_path = os.path.join(EVIDENCE_DIR, os.path.basename(row['evidence_path'] or ''))
    if os.path.exists(ev_path):
        story.append(Spacer(1, 12))
        story.append(Paragraph('VIOLATION EVIDENCE', s_head2))
        try:
            img_w = W - 4*cm
            img_h = img_w * 0.55
            story.append(RLImage(ev_path, width=img_w, height=img_h))
        except Exception:
            pass

    # legal notice
    story.append(Spacer(1, 14))
    story.append(HRFlowable(width='100%', thickness=0.5,
                             color=colors.HexColor('#bdc3c7'), spaceAfter=8))
    story.append(Paragraph(
        'This challan is generated by the AI-Based Automatic Traffic Enforcement System '
        'under Section 74 of the Motor Vehicles Ordinance 1965. '
        'Non-payment within 15 days may result in suspension of driving license '
        'and/or registration. To contest this challan, visit your nearest '
        'Traffic Police office within 7 days.', s_footer))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        f'Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}  |  '
        f'System: AI E-Challan v1.0  |  Challan ID: {challan_no}',
        s_footer))

    # build PDF
    doc.build(story)
    buf.seek(0)

    from flask import send_file
    return send_file(
        buf,
        mimetype='application/pdf',
        as_attachment=True,
        download_name=f'echallan_{challan_no}.pdf'
    )

# ── image analysis ────────────────────────────────────────────────────────────
@app.route("/analyze/image", methods=["POST"])
def analyze_image():
    if 'file' not in request.files:
        return jsonify({"error": "No file"}), 400
    f = request.files['file']
    if not f or not _allowed(f.filename, ALLOWED_IMG):
        return jsonify({"error": "Bad file type. Use jpg/png/bmp/webp"}), 400

    save_db = request.form.get('save_to_db','true').lower() == 'true'
    arr     = np.frombuffer(f.read(), np.uint8)
    frame   = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"error": "Cannot decode image"}), 400

    try:
        hm, pm, rd = get_models()
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 500

    annotated, detections = run_detection_on_frame(frame, hm, pm, rd)

    # pick first result for summary
    d            = detections[0] if detections else {}
    is_violation = d.get('is_violation', False)
    plate_text   = d.get('plate_text',  'UNREADABLE')
    plate_conf   = d.get('plate_conf',  0.0)
    helmet_label = 'No Helmet' if is_violation else \
                   ('Helmet' if d.get('label')=='helmet' else 'Not detected')
    helmet_conf  = d.get('conf', 0.0)

    challan_id = ev_fname = None
    if is_violation and save_db:
        track_id = int(time.time()*1000) % 100000
        ev_fname, ts_str = _save_evidence(annotated.copy(), plate_text,
                                          helmet_conf, track_id)
        conn       = get_db()
        challan_id = save_challan(conn, track_id, plate_text,
                                  helmet_conf, ts_str, ev_fname)
        conn.close()

    _, buf  = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 88])
    img_b64 = base64.b64encode(buf).decode()

    return jsonify({
        "is_violation":  is_violation,
        "violations":    1 if is_violation else 0,
        "helmet_status": helmet_label,
        "helmet_conf":   round(helmet_conf * 100, 1),
        "plate_text":    plate_text,
        "plate_conf":    round(plate_conf * 100, 1),
        "result_img":    f"data:image/jpeg;base64,{img_b64}",
        "challan_id":    challan_id,
        "evidence":      ev_fname,
        "saved_to_db":   bool(challan_id),
        "detections":    detections,
    })

# ── video analysis (SSE stream) ───────────────────────────────────────────────
@app.route("/analyze/video", methods=["POST"])
def analyze_video():
    if 'file' not in request.files:
        return jsonify({"error": "No file"}), 400
    f = request.files['file']
    if not f or not _allowed(f.filename, ALLOWED_VID):
        return jsonify({"error": "Bad file type. Use mp4/avi/mov/mkv"}), 400

    save_db     = request.form.get('save_to_db','true').lower() == 'true'
    skip_frames = int(request.form.get('skip_frames', 5))  # default 5 for speed

    fpath = os.path.join(UPLOAD_DIR,
                         f"{uuid.uuid4().hex}_{secure_filename(f.filename)}")
    f.save(fpath)

    def generate():
        def sse(d): return f"data: {json.dumps(d)}\n\n"

        try:
            hm, pm, rd = get_models()
        except FileNotFoundError as e:
            yield sse({"type":"error","message":str(e)}); return

        yield sse({"type":"status","message":"Models ready. Opening video…"})

        cap   = cv2.VideoCapture(fpath)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        fps   = cap.get(cv2.CAP_PROP_FPS) or 25
        yield sse({"type":"info","total_frames":total,"fps":round(fps,1)})

        seen   = {}        # plate → last timestamp
        viols  = []
        tctr   = 0
        fc     = 0
        conn   = get_db() if save_db else None

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            fc += 1
            if fc % skip_frames != 0: continue

            annotated, detections = run_detection_on_frame(frame, hm, pm, rd)

            for d in detections:
                plate = d['plate_text']
                now   = time.time()
                if plate in seen and (now - seen[plate]) < 60:
                    continue
                seen[plate] = now
                tctr += 1
                ev_fname, ts_str = _save_evidence(
                    annotated.copy(), plate, d['conf'], tctr)
                cid = save_challan(conn, tctr, plate, d['conf'],
                                   ts_str, ev_fname) if (save_db and conn) else None
                viols.append({"plate":plate,"conf":d['conf'],
                               "timestamp":ts_str,"evidence":ev_fname})
                yield sse({"type":"violation","plate":plate,
                           "conf":round(d['conf']*100,1),
                           "timestamp":ts_str,"evidence":ev_fname,
                           "challan_id":cid,"frame":fc})

            if (fc // skip_frames) % 20 == 0:
                pct = min(int(fc/total*100), 99)
                yield sse({"type":"progress","pct":pct,
                           "frame":fc,"violations":len(viols)})

        cap.release()
        if conn: conn.close()
        try: os.remove(fpath)
        except: pass
        yield sse({"type":"done","violations":len(viols),"records":viols})

    return Response(stream_with_context(generate()),
                    mimetype="text/event-stream",
                    headers={"Cache-Control":"no-cache",
                             "X-Accel-Buffering":"no"})

# ── seed demo ─────────────────────────────────────────────────────────────────
def seed_demo_data():
    conn  = get_db()
    count = conn.execute("SELECT COUNT(*) FROM challans").fetchone()[0]
    if count == 0:
        conn.executemany(
            "INSERT INTO challans (track_id,plate,violation,confidence,"
            "timestamp,evidence_path,status) VALUES (?,?,?,?,?,?,?)",
            [(1,"LHR-1234","No Helmet",0.92,"2026-06-08 09:15:22",
              "violation_demo_001.jpg","pending"),
             (2,"ABC-5678","No Helmet",0.87,"2026-06-08 09:17:45",
              "violation_demo_002.jpg","approved"),
             (3,"KHI-9012","No Helmet",0.76,"2026-06-08 09:20:03",
              "violation_demo_003.jpg","rejected")])
        conn.commit()
        print("[Dashboard] Seeded 3 demo records.")
    conn.close()

if __name__ == "__main__":
    seed_demo_data()
    # Pre-warm models in background so first analyze request isn't slow
    import threading
    def _warm():
        try:
            print("[Dashboard] Pre-loading models...")
            get_models()
            print("[Dashboard] Models ready.")
        except Exception as e:
            print(f"[Dashboard] Model pre-load skipped: {e}")
    threading.Thread(target=_warm, daemon=True).start()

    print(f"[Dashboard] DB      : {DB_PATH}")
    print(f"[Dashboard] Evidence: {EVIDENCE_DIR}")
    print("[Dashboard] URL     : http://localhost:5000")
    app.run(debug=False, port=5000, use_reloader=False, threaded=True)
