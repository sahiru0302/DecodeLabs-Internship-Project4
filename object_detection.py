import os
import sys
import numpy as np
import cv2
import base64

PROTOTXT_CANDIDATES = ["MobileNetSSD_deploy.prototxt.txt", "MobileNetSSD_deploy.prototxt", "deploy.prototxt"]
MODEL_CANDIDATES = ["MobileNetSSD_deploy.caffemodel", "mobilenet_iter_73000.caffemodel"]

CONFIDENCE_THRESHOLD = 0.80   # The Gatekeeper Rule's 80% minimum standard

# The 20 VOC classes (+ background)
CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car",
    "cat", "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]

np.random.seed(42)
COLORS = np.random.uniform(0, 255, size=(len(CLASSES), 3))

# Base64 Converter for Web Display
def bgr_to_base64_png(img):
    _, buffer = cv2.imencode('.png', img)
    return base64.b64encode(buffer).decode('utf-8')

def find_file(candidates):
    for name in candidates:
        if os.path.exists(name):
            return name
    return None

# Global Model Cache
NET_CACHE = None

def load_network():
    global NET_CACHE
    if NET_CACHE is not None:
        return NET_CACHE

    prototxt = find_file(PROTOTXT_CANDIDATES)
    model = find_file(MODEL_CANDIDATES)

    if not prototxt or not model:
        return None

    # OpenCV 4.x සහ OpenCV 5.x දෙකටම හරියන විදිහට Model එක Load කිරීම
    if hasattr(cv2.dnn, 'readNetFromCaffe'):
        NET_CACHE = cv2.dnn.readNetFromCaffe(prototxt, model)
    else:
        NET_CACHE = cv2.dnn.readNet(model, prototxt)

    return NET_CACHE

def print_setup_instructions():
    print("=" * 70)
    print("MODEL FILES NOT FOUND")
    print("=" * 70)
    print("Path 2 (Object Detection) needs two pretrained MobileNet-SSD files:")
    print("  1. MobileNetSSD_deploy.prototxt.txt")
    print("  2. MobileNetSSD_deploy.caffemodel")
    print("=" * 70)

# ---------------------------------------------------------------------------
# PHASE 1 (PRE-PROCESSING): Build the 4D blob the network expects
# ---------------------------------------------------------------------------
def build_blob(image):
    blob = cv2.dnn.blobFromImage(
        image, scalefactor=0.007843, size=(300, 300),
        mean=(127.5, 127.5, 127.5), swapRB=False, crop=False,
    )
    return blob

def run_detection(net, image):
    blob = build_blob(image)
    net.setInput(blob)
    detections = net.forward()
    return detections

# ---------------------------------------------------------------------------
# PHASE 2 (SCORING + OUTPUT): Confidence gate + bounding box drawing
# ---------------------------------------------------------------------------
def postprocess_and_draw(image, detections, confidence_threshold=CONFIDENCE_THRESHOLD):
    h, w = image.shape[:2]
    output = image.copy()
    kept = []
    dropped = []

    for i in range(detections.shape[2]):
        confidence = float(detections[0, 0, i, 2])
        class_id = int(detections[0, 0, i, 1])
        label_name = CLASSES[class_id] if 0 <= class_id < len(CLASSES) else f"class_{class_id}"

        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])   # Translation step
        (x1, y1, x2, y2) = box.astype("int")

        if confidence >= confidence_threshold:
            color = COLORS[class_id % len(COLORS)]
            label = f"{label_name}: {confidence * 100:.1f}%"
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
            text_y = y1 - 10 if y1 - 10 > 10 else y1 + 20
            cv2.putText(output, label, (x1, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

            kept.append({
                "label": label_name, 
                "confidence": round(confidence * 100, 1),
                "box_xywh": (int(x1), int(y1), int(x2 - x1), int(y2 - y1)),
            })
        elif confidence >= 0.15:
            dropped.append({
                "label": label_name, 
                "confidence": round(confidence * 100, 1)
            })

    return output, kept, dropped

# ---------------------------------------------------------------------------
# MAIN WEB FUNCTION: app.py එකෙන් Call කරන එකම Function එක
# ---------------------------------------------------------------------------
def process_image_detection(image):
    net = load_network()
    if net is None:
        raise FileNotFoundError("MobileNetSSD Model files (.prototxt / .caffemodel) not found in folder!")

    detections = run_detection(net, image)
    output, kept, dropped = postprocess_and_draw(image, detections)

    return {
        "image_b64": bgr_to_base64_png(output),
        "kept": kept,
        "dropped": dropped
    }

# ---------------------------------------------------------------------------
# SELF-TEST MODE
# ---------------------------------------------------------------------------
def run_selftest():
    print("Running in SELF-TEST mode...")
    canvas = np.full((400, 600, 3), 245, dtype="uint8")

    synthetic_detections = np.array([[[
        [0, 15, 0.93, 0.10, 0.15, 0.45, 0.85],   # person, 93% -> PASS
        [0, 8,  0.91, 0.55, 0.20, 0.90, 0.70],   # cat,    91% -> PASS
        [0, 7,  0.62, 0.20, 0.60, 0.50, 0.95],   # car,    62% -> DROPPED
    ]]], dtype="float32")

    output, kept, dropped = postprocess_and_draw(canvas, synthetic_detections)
    cv2.imwrite("selftest_output.png", output)

    assert len(kept) == 2, "Self-test failed"
    print("SELF-TEST PASSED - pipeline logic verified correct.")

# ---------------------------------------------------------------------------
# MAIN (CLI Mode)
# ---------------------------------------------------------------------------
def main():
    if "--selftest" in sys.argv:
        run_selftest()
        return

    net = load_network()
    if net is None:
        print_setup_instructions()
        return

    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    image_path = args[0] if args else None

    if not image_path or not os.path.exists(image_path):
        print("Usage: python object_detection.py <path_to_image.jpg>")
        return

    image = cv2.imread(image_path)
    if image is None:
        print(f"Could not read image: {image_path}")
        return

    detections = run_detection(net, image)
    output, kept, dropped = postprocess_and_draw(image, detections)
    cv2.imwrite("detection_output.png", output)

    print(f"Detections passing >= {int(CONFIDENCE_THRESHOLD*100)}% confidence: {len(kept)}")
    for det in kept:
        print(f"  - {det['label']}: {det['confidence']}% at box={det['box_xywh']}")

if __name__ == "__main__":
    main()