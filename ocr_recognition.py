import os
import sys
import cv2
import numpy as np
import pytesseract
import base64

# Windows වල Tesseract install වෙලා තියෙන තැන
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

CONFIDENCE_THRESHOLD = 80   # pytesseract reports confidence as 0-100, not 0-1
PSM_MODE = 6                # 6 = "single uniform block of text"


# ---------------------------------------------------------------------------
# Helper Function: OpenCV Image එක Base64 Web Format එකට හැරවීම
# ---------------------------------------------------------------------------
def bgr_to_base64_png(img):
    _, buffer = cv2.imencode('.png', img)
    return base64.b64encode(buffer).decode('utf-8')


# ---------------------------------------------------------------------------
# OPTIONAL: generate a sample "scanned document" if the user gave no image
# ---------------------------------------------------------------------------
def create_sample_image_if_missing(path="sample_input.png"):
    if os.path.exists(path):
        return path

    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (800, 300), color=(235, 235, 230))
    draw = ImageDraw.Draw(img)

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 34)
    except Exception:
        font = ImageFont.load_default()

    draw.text((40, 40), "DECODELABS INVOICE 00452", fill=(20, 20, 20), font=font)
    draw.text((40, 115), "ITEM: SERVER RACK UNIT", fill=(20, 20, 20), font=font)
    draw.text((40, 190), "TOTAL: $1499.00", fill=(20, 20, 20), font=font)

    arr = np.array(img)
    rng = np.random.default_rng(7)
    noise_mask = rng.random(arr.shape[:2]) < 0.015          # sprinkle scanner-grain noise
    arr[noise_mask] = rng.integers(0, 255, size=(noise_mask.sum(), 3))

    noisy_img = Image.fromarray(arr).rotate(1.2, fillcolor=(235, 235, 230), expand=False)
    noisy_img.save(path)
    print(f"No input image given — generated a sample document -> {path}")
    return path


# ---------------------------------------------------------------------------
# PHASE 1: Systematic Image Pre-Processing ("The Logic Skeleton")
# ---------------------------------------------------------------------------
def preprocess_image(bgr_image):
    """
    Step 1: Grayscale Conversion
    Step 2: Gaussian Blur
    Step 3: Adaptive Thresholding (Otsu's Method)
    """
    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    otsu_cutoff, thresholded = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return thresholded, otsu_cutoff


# ---------------------------------------------------------------------------
# PHASE 2: Library Integration — run the OCR engine
# ---------------------------------------------------------------------------
def run_ocr(processed_image, psm_mode=PSM_MODE):
    config = f"--psm {psm_mode}"
    data = pytesseract.image_to_data(
        processed_image, config=config, output_type=pytesseract.Output.DICT
    )
    return data


# ---------------------------------------------------------------------------
# PHASE 3: The 80% Threshold — The Confidence Filter (Gatekeeper Rule)
# ---------------------------------------------------------------------------
def apply_confidence_gate(data, threshold=CONFIDENCE_THRESHOLD):
    kept_words, dropped_words = [], []

    for i in range(len(data["text"])):
        word = data["text"][i].strip()
        if word == "":
            continue

        try:
            conf = int(float(data["conf"][i]))
        except (ValueError, TypeError):
            conf = -1

        entry = {
            "text": word,
            "confidence": conf,
            "box": (data["left"][i], data["top"][i], data["width"][i], data["height"][i]),
        }

        (kept_words if conf >= threshold else dropped_words).append(entry)

    return kept_words, dropped_words


# ---------------------------------------------------------------------------
# PHASE 4: Visual Confirmation
# ---------------------------------------------------------------------------
def draw_annotations(original_image, kept_words, dropped_words):
    canvas = original_image.copy()

    for w in kept_words:
        x, y, bw, bh = w["box"]
        cv2.rectangle(canvas, (x, y), (x + bw, y + bh), (0, 170, 0), 2)
        cv2.putText(canvas, f'{w["confidence"]}%', (x, max(y - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 120, 0), 1)

    for w in dropped_words:
        x, y, bw, bh = w["box"]
        cv2.rectangle(canvas, (x, y), (x + bw, y + bh), (0, 0, 220), 2)
        cv2.putText(canvas, f'{w["confidence"]}%', (x, max(y - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 180), 1)

    return canvas


# ---------------------------------------------------------------------------
# MAIN WEB FUNCTION: app.py එකට සන්නිවේදනය කරන කොටස
# ---------------------------------------------------------------------------
def process_image_ocr(bgr_image):
    """
    app.py වෙතින් එවන Image matrix එක ගෙන Web එකට අවශ්‍ය Format එකට සකසා යවයි.
    """
    # 1. Preprocessing
    thresholded, otsu_cutoff = preprocess_image(bgr_image)
    
    # 2. OCR Run
    data = run_ocr(thresholded)
    
    # 3. 80% Gatekeeper
    kept, dropped = apply_confidence_gate(data)
    
    # 4. Annotations
    annotated = draw_annotations(bgr_image, kept, dropped)
    
    # Words array සකස් කිරීම
    words_list = []
    for w in kept:
        words_list.append({"text": w["text"], "confidence": w["confidence"], "passed": True})
    for w in dropped:
        words_list.append({"text": w["text"], "confidence": w["confidence"], "passed": False})

    final_text = " ".join(w["text"] for w in kept)
    avg_conf = sum(w["confidence"] for w in kept) / len(kept) if kept else 0
    gate_passed = len(kept) > 0 and avg_conf >= CONFIDENCE_THRESHOLD

    return {
        "original_b64": bgr_to_base64_png(bgr_image),
        "preprocessed_b64": bgr_to_base64_png(thresholded),
        "annotated_b64": bgr_to_base64_png(annotated),
        "words": words_list,
        "extracted_text": final_text,
        "gate_passed": gate_passed,
        "avg_confidence": round(avg_conf, 1),
        "otsu_cutoff": round(otsu_cutoff, 1)
    }


# ---------------------------------------------------------------------------
# CLI PIPELINE (Terminal එකෙන් වෙනම රන් කරන්න ඕන වුණොත්)
# ---------------------------------------------------------------------------
def main():
    image_path = sys.argv[1] if len(sys.argv) > 1 else None

    if image_path is None:
        image_path = create_sample_image_if_missing()
    elif not os.path.exists(image_path):
        print(f"Image not found: {image_path}")
        return

    original = cv2.imread(image_path)
    if original is None:
        print(f"Could not read image: {image_path}")
        return

    res = process_image_ocr(original)

    # Output Debug Save
    cv2.imwrite("preprocessed_debug.png", cv2.imdecode(np.frombuffer(base64.b64decode(res["preprocessed_b64"]), np.uint8), cv2.IMREAD_COLOR))
    cv2.imwrite("ocr_output.png", cv2.imdecode(np.frombuffer(base64.b64decode(res["annotated_b64"]), np.uint8), cv2.IMREAD_COLOR))

    print("=" * 65)
    print(f"Otsu's Method calculated cutoff T = {res['otsu_cutoff']}")
    print(f"Words passing >= {CONFIDENCE_THRESHOLD}%: {len([w for w in res['words'] if w['passed']])}")
    print(f"Extracted text: \"{res['extracted_text']}\"")
    print(f"Gatekeeper validation: {'PASSED' if res['gate_passed'] else 'NOT MET'} (Avg Conf: {res['avg_confidence']}%)")


if __name__ == "__main__":
    main()