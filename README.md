# 👁️ DecodeLabs VisionAI — Object Detection & OCR Engine

> **Project 4: Image or Text Recognition (Basic)**  
> *DecodeLabs Industrial Training Kit — Batch 2026*

DecodeLabs VisionAI is a dual-mode Computer Vision web application that combines **Optical Character Recognition (OCR)** and **Real-time Object Detection** powered by OpenCV, PyTesseract, and MobileNet-SSD. The core architecture strictly adheres to an **80% Confidence Gatekeeper Standard** to eliminate low-certainty detections and hallucinated text.

---

## 🌟 Key Features & Gatekeeper Rules

### 📝 Path 1: Text Recognition (OCR)
- **Pre-Processing Pipeline:** Image cleanup via Grayscale conversion, Gaussian Blur, and Adaptive Otsu's Thresholding to maximize OCR accuracy.
- **Tesseract Engine:** Uses PyTesseract with Page Segmentation Mode (`--psm 6`) for block text processing.
- **80% Confidence Filter:** 
  - 🟢 **Passed (≥ 80%):** Validated text highlighted with Green bounding boxes.
  - 🔴 **Dropped (< 80%):** Noise/unclear text highlighted with Red bounding boxes and filtered out from the final text result.

### 👁️ Path 2: Object Detection
- **Model:** Pre-trained MobileNet-SSD Caffe model (`VOC0712`, mAP=0.727).
- **Pre-Processing Integrity:** Constructing a 4D Blob (`300x300` resize, mean subtraction `127.5`, scalefactor `0.007843`).
- **Accuracy Benchmarking:** Drops any candidate detection with a softmax confidence score below **80%**.
- **Visual Confirmation:** Draws labeled color-coded bounding boxes on recognized targets.

### 💻 Modern Web UI
- Built with **Flask** backend and a **Glassmorphism Design System**.
- Instant drag-and-drop image upload.
- Side-by-side display of processed images and extracted data/metrics.

---

## 📂 Project Structure

```text
vision_ai_project/
├── app.py                      # Flask Application & Core Vision Logic
├── static/
│   └── uploads/                # Directory for input & output image storage
├── templates/
│   └── index.html              # Glassmorphism Frontend Dashboard
├── deploy.prototxt             # MobileNet-SSD Network Architecture
├── MobileNetSSD_deploy.caffemodel # MobileNet-SSD Pre-trained Weights (~23MB)
└── README.md                   # Project Documentation