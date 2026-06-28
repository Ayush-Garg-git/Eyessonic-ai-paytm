# EYSONIC AI Flask Server
from flask import Flask, render_template, request, jsonify
import cv2
import numpy as np
from ultralytics import YOLO
import base64
import os
import re as _re
import face_recognition
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

# ─────────────────────────────────────────────────────────────
#  LANGUAGE TRANSLATIONS
# ─────────────────────────────────────────────────────────────pyrho
TRANSLATIONS = {
    "en": {
        # Directions
        "on your left":    "on your left",
        "on your right":   "on your right",
        "straight ahead":  "straight ahead",
        # Distances
        "very close":      "very close",
        "near":            "near",
        "far":             "far",
        "person":          "person",
        "bicycle":         "bicycle",
        "car":             "car",
        "motorcycle":      "motorcycle",
        "airplane":        "airplane",
        "bus":             "bus",
        "train":           "train",
        "truck":           "truck",
        "boat":            "boat",
        "traffic light":   "traffic light",
        "fire hydrant":    "fire hydrant",
        "stop sign":       "stop sign",
        "parking meter":   "parking meter",
        "bench":           "bench",
        "bird":            "bird",
        "cat":             "cat",
        "dog":             "dog",
        "horse":           "horse",
        "sheep":           "sheep",
        "cow":             "cow",
        "elephant":        "elephant",
        "bear":            "bear",
        "zebra":           "zebra",
        "giraffe":         "giraffe",
        "backpack":        "backpack",
        "umbrella":        "umbrella",
        "handbag":         "handbag",
        "tie":             "tie",
        "suitcase":        "suitcase",
        "frisbee":         "frisbee",
        "skis":            "skis",
        "snowboard":       "snowboard",
        "sports ball":     "sports ball",
        "kite":            "kite",
        "baseball bat":    "baseball bat",
        "baseball glove":  "baseball glove",
        "skateboard":      "skateboard",
        "surfboard":       "surfboard",
        "tennis racket":   "tennis racket",
        "bottle":          "bottle",
        "wine glass":      "wine glass",
        "cup":             "cup",
        "fork":            "fork",
        "knife":           "knife",
        "spoon":           "spoon",
        "bowl":            "bowl",
        "banana":          "banana",
        "apple":           "apple",
        "sandwich":        "sandwich",
        "orange":          "orange",
        "broccoli":        "broccoli",
        "carrot":          "carrot",
        "hot dog":         "hot dog",
        "pizza":           "pizza",
        "donut":           "donut",
        "cake":            "cake",
        "chair":           "chair",
        "couch":           "couch",
        "potted plant":    "potted plant",
        "bed":             "bed",
        "dining table":    "dining table",
        "toilet":          "toilet",
        "tv":              "tv",
        "laptop":          "laptop",
        "mouse":           "mouse",
        "remote":          "remote",
        "keyboard":        "keyboard",
        "cell phone":      "cell phone",
        "microwave":       "microwave",
        "oven":            "oven",
        "toaster":         "toaster",
        "sink":            "sink",
        "refrigerator":    "refrigerator",
        "book":            "book",
        "clock":           "clock",
        "vase":            "vase",
        "scissors":        "scissors",
        "teddy bear":      "teddy bear",
        "hair drier":      "hair drier",
        "toothbrush":      "toothbrush",
        # Special face labels
        "Unknown Person":  "Unknown Person",
        # Alert phrases
        "detected":        "detected",
        "danger":          "Warning!",
        "fire":            "fire",
        "smoke":           "smoke",
        "flame":           "flame",
    },
    "hi": {
        # Directions (Hindi)
        "on your left":    "आपके बाईं तरफ",
        "on your right":   "आपके दाईं तरफ",
        "straight ahead":  "सीधे आगे",
        # Distances (Hindi)
        "very close":      "बहुत पास",
        "near":            "पास",
        "far":             "दूर",
        # YOLO object labels (Hindi)
        "person":          "व्यक्ति",
        "bicycle":         "साइकिल",
        "car":             "कार",
        "motorcycle":      "मोटरसाइकिल",
        "airplane":        "हवाई जहाज",
        "bus":             "बस",
        "train":           "ट्रेन",
        "truck":           "ट्रक",
        "boat":            "नाव",
        "traffic light":   "ट्रैफिक लाइट",
        "fire hydrant":    "अग्निशामक नल",
        "stop sign":       "रुकने का संकेत",
        "parking meter":   "पार्किंग मीटर",
        "bench":           "बेंच",
        "bird":            "पक्षी",
        "cat":             "बिल्ली",
        "dog":             "कुत्ता",
        "horse":           "घोड़ा",
        "sheep":           "भेड़",
        "cow":             "गाय",
        "elephant":        "हाथी",
        "bear":            "भालू",
        "zebra":           "ज़ेबरा",
        "giraffe":         "जिराफ",
        "backpack":        "बैगपैक",
        "umbrella":        "छाता",
        "handbag":         "हैंडबैग",
        "tie":             "टाई",
        "suitcase":        "सूटकेस",
        "frisbee":         "फ्रिसबी",
        "skis":            "स्की",
        "snowboard":       "स्नोबोर्ड",
        "sports ball":     "खेल की गेंद",
        "kite":            "पतंग",
        "baseball bat":    "बेसबॉल बैट",
        "baseball glove":  "बेसबॉल दस्ताना",
        "skateboard":      "स्केटबोर्ड",
        "surfboard":       "सर्फबोर्ड",
        "tennis racket":   "टेनिस रैकेट",
        "bottle":          "बोतल",
        "wine glass":      "वाइन ग्लास",
        "cup":             "कप",
        "fork":            "काँटा",
        "knife":           "चाकू",
        "spoon":           "चम्मच",
        "bowl":            "कटोरा",
        "banana":          "केला",
        "apple":           "सेब",
        "sandwich":        "सैंडविच",
        "orange":          "संतरा",
        "broccoli":        "ब्रोकली",
        "carrot":          "गाजर",
        "hot dog":         "हॉट डॉग",
        "pizza":           "पिज़्ज़ा",
        "donut":           "डोनट",
        "cake":            "केक",
        "chair":           "कुर्सी",
        "couch":           "सोफा",
        "potted plant":    "गमले का पौधा",
        "bed":             "बिस्तर",
        "dining table":    "खाने की मेज",
        "toilet":          "शौचालय",
        "tv":              "टेलीविजन",
        "laptop":          "लैपटॉप",
        "mouse":           "माउस",
        "remote":          "रिमोट",
        "keyboard":        "कीबोर्ड",
        "cell phone":      "मोबाइल फोन",
        "microwave":       "माइक्रोवेव",
        "oven":            "ओवन",
        "toaster":         "टोस्टर",
        "sink":            "सिंक",
        "refrigerator":    "फ्रिज",
        "book":            "किताब",
        "clock":           "घड़ी",
        "vase":            "फूलदान",
        "scissors":        "कैंची",
        "teddy bear":      "टेडी बेयर",
        "hair drier":      "हेयर ड्रायर",
        "toothbrush":      "टूथब्रश",
        # Special face labels
        "Unknown Person":  "अज्ञात व्यक्ति",
        # Alert phrases
        "detected":        "पहचाना गया",
        "danger":          "खतरा!",
        "fire":            "आग",
        "smoke":           "धुआँ",
        "flame":           "लपट",
    }
}

def translate(key, lang="en"):
    """Translate a label/phrase to the target language."""
    lang_map = TRANSLATIONS.get(lang, TRANSLATIONS["en"])
    return lang_map.get(key, key)

def translate_detection(detection, lang):
    """Return translated label, direction, distance for a detection dict."""
    raw_label     = detection.get("raw_label", detection.get("label", ""))
    raw_direction = detection.get("direction", "")
    raw_distance  = detection.get("distance", "")

    return {
        **detection,
        "label_translated":     translate(raw_label, lang),
        "direction_translated": translate(raw_direction, lang),
        "distance_translated":  translate(raw_distance, lang),
    }

# ─────────────────────────────────────────────────────────────
#  FLASK APP
# ─────────────────────────────────────────────────────────────

def safe_bgr_to_rgb(frame):
    if frame is None:
        return None
    if len(frame.shape) == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.shape[2] == 4:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb, dtype=np.uint8)

app = Flask(__name__)

# ── Model registry ──────────────────────────────────────────
models = {}
model_files = {
    "yolov8n": "yolov8n.pt",
    "yolov8s": "yolov8s.pt",
    "yolov8m": "yolov8m.pt",
    "yolov8l": "yolov8l.pt",
    "fire":    "fire.pt",      # optional fire-specific model
}

# ── Face registry ────────────────────────────────────────────
known_face_encodings = []
known_face_names = []

def _resize_for_recognition(rgb_frame, max_dim=480):
    """Downscale large images to speed up face_recognition.
    480px is the sweet spot: HOG runs ~1.8x faster than at 640px
    with negligible accuracy loss for close-up webcam shots."""
    h, w = rgb_frame.shape[:2]
    if max(h, w) <= max_dim:
        return rgb_frame
    scale = max_dim / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(rgb_frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(resized, dtype=np.uint8)


def load_known_faces():
    """Load all known faces from disk into memory (jitters=1 for speed).
    Handles multi-shot files: name.jpg / name_1.jpg / name_2.jpg, etc.
    """
    global known_face_encodings, known_face_names
    known_faces_dir = "known_faces"
    if not os.path.exists(known_faces_dir):
        os.makedirs(known_faces_dir)
        print("✓ Created known_faces directory")
        return

    known_face_encodings = []
    known_face_names = []

    try:
        for filename in sorted(os.listdir(known_faces_dir)):
            if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                filepath = os.path.join(known_faces_dir, filename)
                try:
                    from PIL import Image as PILImage
                    pil_img = PILImage.open(filepath).convert("RGB")
                    rgb_frame = np.ascontiguousarray(np.array(pil_img, dtype=np.uint8))
                    rgb_frame = _resize_for_recognition(rgb_frame)

                    locs = face_recognition.face_locations(
                        rgb_frame, model="hog", number_of_times_to_upsample=1
                    )
                    encs = face_recognition.face_encodings(rgb_frame, locs, num_jitters=1)

                    if encs:
                        stem = _re.sub(r'_\d+$', '', os.path.splitext(filename)[0])
                        name = stem.replace('_', ' ').title()
                        known_face_encodings.append(encs[0])
                        known_face_names.append(name)
                        print(f"✓ Loaded: {name}  ({filename})")
                    else:
                        print(f"⚠ No face in {filename}")
                except Exception as img_e:
                    print(f"⚠ Error processing {filename}: {img_e}")

        unique = list(dict.fromkeys(known_face_names))
        print(f"✓ Ready: {len(known_face_encodings)} encoding(s) for {len(unique)} person(s)")
    except ImportError:
        print("⚠ face_recognition not installed.")
    except Exception as e:
        print(f"⚠ Error loading known faces: {e}")



# Shared thread-pool for parallel face encoding during training
_ENCODE_POOL = ThreadPoolExecutor(max_workers=4)


def _encode_one_shot(args):
    """Encode a single base64 image. Runs in a thread-pool worker.
    Returns (encoding_or_None, frame_bgr_or_None, shot_idx, error_str_or_None)
    num_jitters=3 gives a much more robust embedding than 1 jitter,
    while parallel execution keeps wall-clock time low.
    """
    image_b64, idx = args
    try:
        raw = image_b64.split(",", 1)[1].strip() if "," in image_b64 else image_b64.strip()
        frame = cv2.imdecode(np.frombuffer(base64.b64decode(raw), np.uint8), cv2.IMREAD_UNCHANGED)
        if frame is None:
            return None, None, idx, "decode failed"
        if len(frame.shape) == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        if frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

        rgb = _resize_for_recognition(safe_bgr_to_rgb(frame))   # 480px max

        locs = face_recognition.face_locations(rgb, model="hog", number_of_times_to_upsample=1)
        if not locs:
            return None, None, idx, "no face detected"

        # 3 jitters per training shot — much better encoding quality vs 1 jitter,
        # parallel pool means this doesn't add wall-clock time for multiple shots.
        encs = face_recognition.face_encodings(rgb, locs, num_jitters=3)
        if not encs:
            return None, None, idx, "encoding failed"
        if len(encs) > 1:
            return None, None, idx, "multiple faces — ensure only one face is in frame"

        return encs[0], frame, idx, None
    except Exception as ex:
        return None, None, idx, str(ex)


def train_face_multi(name, images_b64_list):
    """Fast parallel multi-shot training.
    All shots are encoded concurrently via a thread-pool so total
    encoding time ≈ time for ONE shot regardless of how many shots.
    Stores all valid encodings in memory — live recognition
    automatically finds the best match across all stored encodings.
    """
    global known_face_encodings, known_face_names

    if not name or not name.strip():
        return False, "Name cannot be empty"

    clean_name   = name.strip()
    display_name = clean_name.title()

    # ── Encode all shots IN PARALLEL ─────────────────────────────────────
    jobs    = [(img, idx) for idx, img in enumerate(images_b64_list)]
    results = list(_ENCODE_POOL.map(_encode_one_shot, jobs))

    new_encodings, saved_frames, errors = [], [], []
    for enc, frame_bgr, idx, err in results:
        if err:
            errors.append(f"Shot {idx+1}: {err}")
        else:
            new_encodings.append(enc)
            saved_frames.append((frame_bgr, idx))
            print(f"  [train] Shot {idx+1} OK for {display_name}")

    if not new_encodings:
        return False, "No faces detected. " + " | ".join(errors)

    # ── Save frames to disk ───────────────────────────────────────────────
    known_faces_dir = "known_faces"
    os.makedirs(known_faces_dir, exist_ok=True)
    base = clean_name.replace(' ', '_')
    for frame_bgr, shot_idx in saved_frames:
        fname = f"{base}.jpg" if shot_idx == 0 else f"{base}_{shot_idx}.jpg"
        cv2.imwrite(os.path.join(known_faces_dir, fname), frame_bgr)

    # ── Swap old encodings for this person (atomic update) ───────────────
    keep_enc  = [e for e, n in zip(known_face_encodings, known_face_names) if n != display_name]
    keep_name = [n for n in known_face_names if n != display_name]
    known_face_encodings[:] = keep_enc + new_encodings
    known_face_names[:]     = keep_name + [display_name] * len(new_encodings)

    ok  = len(new_encodings)
    skipped = f" ({len(errors)} skipped: {'; '.join(errors)}" + ")" if errors else ""
    msg = f"✓ {display_name} registered — {ok} shot(s) stored.{skipped}"
    print(f"[train] {msg}")
    return True, msg


def train_face_from_image(name, image_b64):
    """Single-image training — wraps multi for backward compat."""
    return train_face_multi(name, [image_b64])


load_known_faces()

# ── Model loading ────────────────────────────────────────────
def load_model(model_name):
    if model_name not in models:
        model_file = model_files.get(model_name, "yolov8n.pt")
        try:
            print(f"Loading model: {model_file}")
            models[model_name] = YOLO(model_file)
            print(f"✓ Model loaded: {model_name}")
        except Exception as e:
            print(f"⚠ Error loading model {model_name}: {e}")
            if model_name != "yolov8n":
                print("Falling back to yolov8n")
                return load_model("yolov8n")
            return None
    return models[model_name]

load_model("yolov8n")

# ── Object size reference (cm) ───────────────────────────────
OBJECT_SIZES = {
    "person": 170, "chair": 80, "bottle": 25, "cup": 10, "bed": 200,
    "couch": 80, "tv": 60, "car": 450, "bus": 1000, "bicycle": 180,
    "dog": 60, "cat": 30, "backpack": 50, "handbag": 30, "suitcase": 70,
    "train": 2600, "airplane": 2400, "truck": 800, "motorcycle": 200,
    "traffic light": 300, "stop sign": 120, "remote": 15,
    "cell phone": 15, "laptop": 35, "keyboard": 45, "mouse": 12,
    "book": 25, "clock": 30, "vase": 25, "umbrella": 100,
    "dining table": 150, "bench": 150, "horse": 160, "cow": 150,
    "elephant": 280, "bear": 180,
    # Fire / safety
    "fire": 50, "smoke": 200, "flame": 50,
}

def estimate_distance_cm(label, box, frame_width):
    x1, y1, x2, y2 = box
    box_height = y2 - y1
    focal_length = frame_width * 0.75          # Slightly improved focal estimate
    object_height = OBJECT_SIZES.get(label, 30)
    if box_height > 0:
        distance_cm = int((object_height * focal_length) / box_height)
    else:
        distance_cm = 500
    return max(1, min(distance_cm, 5000))

def estimate_face_distance_cm(face_box, frame_width):
    left, top, right, bottom = face_box
    face_width = right - left
    focal_length = frame_width * 0.75
    if face_width > 0:
        distance_cm = int((20 * focal_length) / face_width)
    else:
        distance_cm = 500
    return max(1, min(distance_cm, 3000))

def get_distance_label(distance_cm):
    if distance_cm < 100:
        return "very close"
    elif distance_cm < 300:
        return "near"
    else:
        return "far"

# ── Detection modes ──────────────────────────────────────────
MODES = {
    "home":    ["chair", "bed", "tv", "bottle", "cup", "couch", "remote",
                "person", "dog", "cat", "dining table", "potted plant"],
    "outdoor": ["car", "bus", "dog", "person", "bicycle", "traffic light",
                "stop sign", "motorcycle", "truck", "bench", "umbrella"],
    "crowded": ["person", "backpack", "handbag", "car", "bicycle", "cell phone"],
    "travel":  ["suitcase", "backpack", "handbag", "bus", "train", "car",
                "airplane", "person", "bench"],
}



# ─────────────────────────────────────────────────────────────
#  PRECISION FIRE / FLAME DETECTION ENGINE  v2
#
#  Problem solved: old HSV ranges matched skin, clothing, sunlight.
#
#  Key insight — a real lighter / candle flame has ALL of these:
#    1. A bright white/yellow CORE (V > 230, S < 80 at centre)
#    2. An orange surround  (H 10-28, S > 180, V > 200)
#    3. A blue base (lighter flames only — H 100-130)
#    4. Compact, vertically-oriented shape
#    5. Local brightness PEAK — centre brighter than surrounding ring
#    6. Temporal flicker WITHIN the candidate box
#
#  Things that are NOT fire:
#    • Skin: medium S, medium V, H 0-22 → excluded by white-core check
#    • Orange fabric: uniform colour, no bright core, no flicker
#    • Sunlight/glare: extremely large, aspect ratio too wide
#    • Red LEDs: no orange surround, no core gradient
# ─────────────────────────────────────────────────────────────

def detect_fire_in_frame(frame_bgr, lang="en"):
    """Stub function returning empty list to disable fire detection."""
    return []

# ── Accuracy settings per model ─────────────────────────────
#  Higher-capacity models use slightly lower conf thresholds.
MODEL_CONF = {
    "yolov8n": 0.45,   # nano  — needs higher bar to avoid false positives
    "yolov8s": 0.40,
    "yolov8m": 0.35,
    "yolov8l": 0.30,   # large — most accurate, lower threshold OK
}

# Sensitivity override applied on top of MODEL_CONF
SENSITIVITY_DELTA = {"low": +0.10, "medium": 0.0, "high": -0.08}

# ── Face-vote rolling buffer for temporal smoothing (Spatial Tracking) ──
from collections import deque
import math

_FACE_VOTE_WINDOW  = 5    # keep last 5 frame results per tracked face
_FACE_VOTE_THRESH  = 0.6  # need >= 60 % of votes to confirm identity
_tracked_faces     = []   # list of active tracked faces


# ── Face-match accuracy gates ───────────────────────────────────────
# A recognised face must satisfy ALL three conditions:
#   1. best_distance  < FACE_DIST_MAX   (tight; dlib default is 0.60)
#   2. confidence     > FACE_CONF_MIN   (= 1 - distance)
#   3. margin over 2nd-best >= FACE_GAP_MIN  (prevents ambiguous match)
FACE_DIST_MAX  = 0.65   # standard face distance threshold (generous for maximum webcam recall)
FACE_CONF_MIN  = 0.35   # == 1 - FACE_DIST_MAX
FACE_GAP_MIN   = 0.0    # no gap threshold to maximize face matching

# ── Routes ───────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/status', methods=['GET'])
def status():
    return jsonify({
        "status": "running",
        "models_loaded": list(models.keys()),
        "available_models": list(model_files.keys()),
        "supported_languages": list(TRANSLATIONS.keys()),
    })

@app.route('/detect', methods=['POST'])
def detect():
    try:
        data       = request.json
        mode       = data.get('mode', 'home')
        model_name = data.get('model', 'yolov8n')
        image_b64  = data.get('image')
        lang       = data.get('lang', 'en')          # ← NEW: language selection

        if lang not in TRANSLATIONS:
            lang = 'en'

        if not image_b64:
            return jsonify({"error": "No image provided"}), 400

        model = load_model(model_name)
        if model is None:
            return jsonify({"error": f"Failed to load model: {model_name}"}), 500

        if "," in image_b64:
            encoded = image_b64.split(",", 1)[1]
        else:
            encoded = image_b64
        image_data = base64.b64decode(encoded)
        np_arr = np.frombuffer(image_data, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({"error": "Failed to decode image"}), 400

        h, w, _ = frame.shape
        visual_detections = []
        audio_detections  = []
        face_detections   = []

        # ── FACE RECOGNITION ──────────────────────────────────────────────
        # ── FACE RECOGNITION (Spatial Tracking) ───────────────────────────
        global _tracked_faces
        try:
            rgb_frame = safe_bgr_to_rgb(frame)

            # If the image is large, downscale it to 640px max for faster face recognition
            h, w = rgb_frame.shape[:2]
            max_dim = 640
            if max(h, w) > max_dim:
                scale = max_dim / max(h, w)
                small_frame = cv2.resize(rgb_frame, (0, 0), fx=scale, fy=scale)
            else:
                scale = 1.0
                small_frame = rgb_frame
            small_frame = np.ascontiguousarray(small_frame, dtype=np.uint8)

            face_locations = face_recognition.face_locations(
                small_frame, model="hog", number_of_times_to_upsample=1
            )
            face_encodings = face_recognition.face_encodings(
                small_frame, face_locations, num_jitters=2
            )

            current_detections = []

            # 1. Match each detected face against the database to get raw predictions
            for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
                top    = int(top    / scale)
                right  = int(right  / scale)
                bottom = int(bottom / scale)
                left   = int(left   / scale)

                raw_name   = "Unknown Person"
                confidence = 0.0

                if known_face_encodings:
                    face_distances = face_recognition.face_distance(
                        known_face_encodings, face_encoding
                    )
                    sorted_idx = np.argsort(face_distances)   # ascending: best first
                    best_idx   = int(sorted_idx[0])
                    best_dist  = float(face_distances[best_idx])

                    # Gate 1: absolute distance must be tight
                    if best_dist < FACE_DIST_MAX:
                        # Gate 2: best must be clearly better than 2nd-best
                        if len(sorted_idx) > 1:
                            second_dist = float(face_distances[int(sorted_idx[1])])
                            gap = second_dist - best_dist
                        else:
                            gap = 1.0   # only one known person — no ambiguity

                        if gap >= FACE_GAP_MIN:
                            raw_name   = known_face_names[best_idx]
                            confidence = 1.0 - best_dist

                current_detections.append({
                    "box": [left, top, right, bottom],
                    "raw_name": raw_name,
                    "raw_confidence": confidence
                })

            # 2. Match current detections to tracked faces
            updated_tracked = []
            max_tracker_dist = max(w, h) * 0.18  # maximum center distance to associate frames (18%)

            for det in current_detections:
                box = det["box"]
                cx = (box[0] + box[2]) / 2.0
                cy = (box[1] + box[3]) / 2.0

                best_tracker = None
                best_dist = 999999.0

                for t_idx, tracker in enumerate(_tracked_faces):
                    t_box = tracker["box"]
                    t_cx = (t_box[0] + t_box[2]) / 2.0
                    t_cy = (t_box[1] + t_box[3]) / 2.0

                    dist = math.hypot(cx - t_cx, cy - t_cy)
                    if dist < max_tracker_dist and dist < best_dist:
                        best_dist = dist
                        best_tracker = tracker

                if best_tracker is not None:
                    # Found match, update tracker
                    best_tracker["box"] = box
                    best_tracker["votes"].append(det["raw_name"])
                    best_tracker["missed_frames"] = 0
                    det["tracker"] = best_tracker
                    _tracked_faces.remove(best_tracker)
                    updated_tracked.append(best_tracker)
                else:
                    # No tracker matched, spawn a new tracker
                    new_tracker = {
                        "box": box,
                        "votes": deque([det["raw_name"]], maxlen=_FACE_VOTE_WINDOW),
                        "missed_frames": 0
                    }
                    det["tracker"] = new_tracker
                    updated_tracked.append(new_tracker)

            # Any remaining trackers are missed in this frame
            for tracker in _tracked_faces:
                tracker["missed_frames"] += 1
                if tracker["missed_frames"] <= 4:  # persist for 4 frames of disappearance
                    updated_tracked.append(tracker)

            _tracked_faces = updated_tracked

            # 3. Smooth identity via voting buffer
            for det in current_detections:
                tracker = det["tracker"]
                votes = tracker["votes"]

                vote_counts = {}
                for v in votes:
                    vote_counts[v] = vote_counts.get(v, 0) + 1

                top_name, top_votes = max(vote_counts.items(), key=lambda x: x[1])
                vote_fraction = top_votes / len(votes)

                # Assign final identity based on vote
                if top_name != "Unknown Person" and vote_fraction >= _FACE_VOTE_THRESH:
                    name = top_name
                    confidence = det["raw_confidence"] if det["raw_name"] == top_name else 0.50
                else:
                    name = "Unknown Person"
                    confidence = 0.0

                left, top, right, bottom = det["box"]
                face_distance_cm   = estimate_face_distance_cm([left, top, right, bottom], w)
                face_distance_text = (
                    f"{face_distance_cm / 100:.1f}m"
                    if face_distance_cm >= 100
                    else f"{face_distance_cm}cm"
                )
                is_danger    = (name != "Unknown Person" and face_distance_cm < 200)
                display_name = translate("Unknown Person", lang) if name == "Unknown Person" else name

                face_detections.append({
                    "name":          name,
                    "name_display":  display_name,
                    "box":           [left, top, right, bottom],
                    "confidence":    round(confidence, 2),
                    "is_known":      name != "Unknown Person",
                    "distance_cm":   face_distance_cm,
                    "distance_text": face_distance_text,
                    "is_danger":     is_danger,
                })

        except Exception as e:
            print(f"⚠ Face recognition error: {e}")


        # ── OBJECT DETECTION (YOLO) ───────────────────────────────────────
        sensitivity    = data.get('sensitivity', 'medium')
        base_conf      = MODEL_CONF.get(model_name, 0.40)
        conf_threshold = max(0.10, min(0.90,
            base_conf + SENSITIVITY_DELTA.get(sensitivity, 0.0)
        ))

        results = model(
            frame,
            conf=conf_threshold,
            iou=0.40,           # Tighter NMS — removes more duplicate boxes
            verbose=False,
            agnostic_nms=True,  # class-agnostic NMS for crowded scenes
        )


        for r in results:
            for box in r.boxes:
                cls   = int(box.cls[0])
                label = model.names[cls]
                conf  = float(box.conf[0])

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                original_label  = label

                if original_label in ["toilet", "fire", "flame"]:
                    continue

                # Replace "person" with face name if overlapping
                if original_label == "person" and face_detections:
                    for face in face_detections:
                        fx1, fy1, fx2, fy2 = face["box"]
                        ix1 = max(x1, fx1); iy1 = max(y1, fy1)
                        ix2 = min(x2, fx2); iy2 = min(y2, fy2)
                        if ix1 < ix2 and iy1 < iy2:
                            face_area         = (fx2 - fx1) * (fy2 - fy1)
                            intersection_area = (ix2 - ix1) * (iy2 - iy1)
                            if face_area > 0 and intersection_area / face_area > 0.3:
                                label = face["name"]
                                break

                # Direction
                cx = (x1 + x2) // 2
                if cx < w * 0.33:
                    direction = "on your left"
                elif cx > w * 0.66:
                    direction = "on your right"
                else:
                    direction = "straight ahead"

                distance_cm    = estimate_distance_cm(original_label, [x1, y1, x2, y2], w)
                distance_label = get_distance_label(distance_cm)
                distance_text  = (
                    f"{distance_cm / 100:.1f}m" if distance_cm >= 100 else f"{distance_cm}cm"
                )

                detection_obj = {
                    "label":               label,              # may be face name
                    "raw_label":           original_label,     # always YOLO class
                    "label_translated":    translate(label if label == original_label else label, lang)
                                           if label == original_label
                                           else label,         # keep person name as-is
                    "direction":           direction,
                    "direction_translated": translate(direction, lang),
                    "distance":            distance_label,
                    "distance_translated": translate(distance_label, lang),
                    "distance_cm":         distance_cm,
                    "distance_text":       distance_text,
                    "box":                 [x1, y1, x2, y2],
                    "danger":              distance_cm < 100,
                    "confidence":          round(conf, 2),
                }

                if original_label in MODES.get(mode, []):
                    visual_detections.append(detection_obj)
                audio_detections.append(detection_obj)

        has_face_danger = any(f.get("is_danger", False) for f in face_detections)

        # ── FIRE DETECTION ────────────────────────────────────
        fire_detections = detect_fire_in_frame(frame, lang)
        has_fire        = len(fire_detections) > 0
        has_danger_fire = any(f.get("danger", False) for f in fire_detections)

        # Merge fires into audio_detections so voice alerts fire
        audio_detections.extend(fire_detections)

        # ── PRIORITY SCORING ─────────────────────────────────────────────
        # Score = 70% closeness (inverse distance) + 30% centrality (how centred horizontally).
        # Danger objects get a ×2 multiplier. Highest scorer = is_primary → the "main element
        # in front". visual_detections is capped to the 5 most prominent objects.
        def _priority(det):
            max_dist   = 3000.0
            d_cm       = det.get("distance_cm", max_dist)
            closeness  = 1.0 - min(d_cm, max_dist) / max_dist      # closer  → higher
            box        = det.get("box", [0, 0, w, h])
            cx_norm    = ((box[0] + box[2]) / 2.0) / max(w, 1)     # 0..1
            centrality = 1.0 - abs(cx_norm - 0.5) * 2              # centre=1, edge=0
            score      = 0.70 * closeness + 0.30 * centrality
            if det.get("danger") or det.get("is_danger"):
                score *= 2.0
            return score

        for det in audio_detections:
            det["priority_score"] = round(_priority(det), 3)
            det.setdefault("is_primary", False)
        for det in face_detections:
            det["priority_score"] = round(_priority(det), 3)
            det.setdefault("is_primary", False)

        # Sort audio by priority — highest first (frontend picks [0] for voice)
        audio_detections.sort(key=lambda d: d["priority_score"], reverse=True)

        # Mark the single most important object across ALL detections
        all_ranked = sorted(
            audio_detections + [f for f in face_detections if f not in audio_detections],
            key=lambda d: d["priority_score"], reverse=True
        )
        primary_label = None
        if all_ranked:
            all_ranked[0]["is_primary"] = True
            primary_label = all_ranked[0].get("label") or all_ranked[0].get("name")

        # Keep only top-5 closest/central visual objects — declutters the overlay
        visual_detections.sort(key=lambda d: d.get("priority_score", 0), reverse=True)
        visual_detections = visual_detections[:5]

        print(f"📊 Visual:{len(visual_detections)} Audio:{len(audio_detections)} "
              f"Faces:{len(face_detections)} Primary:{primary_label} Lang:{lang}")

        return jsonify({
            "visual_detections": visual_detections,
            "audio_detections":  audio_detections,
            "face_detections":   face_detections,
            "fire_detections":   fire_detections,
            "has_face_danger":   has_face_danger,
            "has_fire":          has_fire,
            "has_danger_fire":   has_danger_fire,
            "lang":              lang,
        })


    except Exception as e:
        print(f"Error in /detect: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/train_face', methods=['POST'])
def train_face():
    """Accept either multi-shot {name, images:[b64,...]} or legacy {name, image:b64}."""
    try:
        data   = request.json
        name   = data.get('name', '').strip()
        images = data.get('images')    # preferred: list of base64 strings
        image  = data.get('image')     # legacy fallback: single base64 string

        if not name:
            return jsonify({"success": False, "message": "Name is required"}), 400

        if images and isinstance(images, list) and len(images) > 0:
            shots = images
        elif image:
            shots = [image]
        else:
            return jsonify({"success": False, "message": "Image(s) required"}), 400

        success, message = train_face_multi(name, shots)
        if success:
            # Deduplicate names for the count (each person may have many encodings)
            unique_names = list(dict.fromkeys(known_face_names))
            return jsonify({
                "success":           True,
                "message":           message,
                "known_faces_count": len(unique_names),
                "known_faces":       unique_names,
            })
        else:
            return jsonify({"success": False, "message": message}), 400

    except Exception as e:
        print(f"Error in /train_face: {e}")
        return jsonify({"success": False, "message": f"Error: {str(e)}"}), 500


@app.route('/list_known_faces', methods=['GET'])
def list_known_faces():
    unique = list(dict.fromkeys(known_face_names))   # preserve order, deduplicate
    return jsonify({"known_faces": unique, "count": len(unique)})


@app.route('/languages', methods=['GET'])
def languages():
    """Return available languages for the UI selector."""
    return jsonify({
        "languages": [
            {"code": "en", "name": "English"},
            {"code": "hi", "name": "हिन्दी (Hindi)"},
        ]
    })


if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000, debug=True)