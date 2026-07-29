import cv2
import numpy as np
from flask import Flask, request, jsonify

# මෙතනින් තමයි ඔයාගේ අනිත් Code දෙක මේකට Link කරගන්නේ!
import ocr_recognition
import object_detection

app = Flask(__name__)

# ---------------------------------------------------------------------------
# ලස්සන Frontend HTML එක (Detection වලටත් Upload දාලා Update කරලා තියෙන්නේ)
# ---------------------------------------------------------------------------
PAGE_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Machine Vision Scanner — DecodeLabs</title>
<style>
  /* (ඔයාගේ කලින් තිබ්බ CSS ටිකමයි - දිග වැඩි නිසා මෙතන කෙටි කළා) */
  :root{ --paper:#ece2cc; --panel:#fbf7ec; --ink:#202b3d; --ink-soft:#5b6478; --red:#e8432e; --green:#2e9e63; --border:#cdbf9e; --blue:#3a6ea5; }
  *{ box-sizing:border-box; font-family:sans-serif; }
  body{ background:var(--paper); color:var(--ink); padding:20px; }
  .app{ max-width:920px; margin:0 auto; background:var(--panel); padding:20px; border:2px solid var(--ink); border-radius:5px; box-shadow:5px 5px 0 rgba(0,0,0,0.1); }
  .tabs{ display:flex; gap:10px; margin-bottom:20px; border-bottom:2px solid var(--ink); padding-bottom:10px;}
  .tab-btn{ padding:10px 20px; cursor:pointer; background:none; border:2px solid transparent; font-weight:bold; }
  .tab-btn.active{ border:2px solid var(--ink); background:var(--ink); color:#fff; }
  .tab-panel{ display:none; }
  .tab-panel.active{ display:block; }
  .scan-zone{ border:2px dashed var(--ink-soft); padding:40px; text-align:center; cursor:pointer; margin-bottom:15px; background:#fff;}
  .scan-zone img{ max-width:100%; max-height:300px; display:none; margin:0 auto;}
  .btn{ padding:10px 20px; background:var(--red); color:#fff; border:none; cursor:pointer; font-weight:bold; }
  .btn:disabled{ opacity:0.5; }
  input[type="file"]{ display:none; }
  .results{ margin-top:20px; padding:20px; border:2px solid var(--border); background:#fff; }
  .gate-pass{ color:var(--green); font-weight:bold; }
  .gate-fail{ color:var(--red); font-weight:bold; }
  .thumb-row{ display:flex; gap:10px; margin-top:10px; }
  .thumb-row img{ width:32%; border:1px solid #ccc; }
</style>
</head>
<body>
<div class="app">
  <h1>Machine Vision Scanner</h1>
  <div class="tabs">
    <button class="tab-btn active" onclick="switchTab('ocr')">Path 1: OCR</button>
    <button class="tab-btn" onclick="switchTab('detect')">Path 2: Detection</button>
  </div>

  <!-- OCR TAB -->
  <div id="tab-ocr" class="tab-panel active">
    <div class="scan-zone" onclick="document.getElementById('file-ocr').click()">
      <div id="placeholder-ocr">Click here to upload Document Image</div>
      <img id="preview-ocr">
    </div>
    <input type="file" id="file-ocr" accept="image/*" onchange="previewFile('ocr')">
    <button class="btn" id="btn-ocr" onclick="runProcess('ocr')" disabled>Run OCR Scan</button>
    <div id="res-ocr" class="results" style="display:none;"></div>
  </div>

  <!-- DETECTION TAB -->
  <div id="tab-detect" class="tab-panel">
    <div class="scan-zone" onclick="document.getElementById('file-detect').click()">
      <div id="placeholder-detect">Click here to upload Image for Detection</div>
      <img id="preview-detect">
    </div>
    <input type="file" id="file-detect" accept="image/*" onchange="previewFile('detect')">
    <button class="btn" id="btn-detect" onclick="runProcess('detect')" disabled>Run Object Detection</button>
    <div id="res-detect" class="results" style="display:none;"></div>
  </div>
</div>

<script>
  let files = { ocr: null, detect: null };

  function switchTab(tab) {
    document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    document.getElementById('tab-' + tab).classList.add('active');
    event.target.classList.add('active');
  }

  function previewFile(type) {
    const file = document.getElementById('file-' + type).files[0];
    if (file) {
      files[type] = file;
      const reader = new FileReader();
      reader.onload = e => {
        document.getElementById('preview-' + type).src = e.target.result;
        document.getElementById('preview-' + type).style.display = 'block';
        document.getElementById('placeholder-' + type).style.display = 'none';
        document.getElementById('btn-' + type).disabled = false;
      }
      reader.readAsDataURL(file);
    }
  }

  async function runProcess(type) {
    const btn = document.getElementById('btn-' + type);
    const resBox = document.getElementById('res-' + type);
    btn.disabled = true;
    btn.innerText = "Processing...";
    resBox.style.display = 'none';

    const formData = new FormData();
    formData.append('image', files[type]);

    try {
      const response = await fetch('/api/' + type, { method: 'POST', body: formData });
      const data = await response.json();
      
      if(data.error) { alert(data.error); return; }

      if(type === 'ocr') {
        resBox.innerHTML = `
          <h3>Extracted Text (≥80% confidence)</h3>
          <p style="font-family:monospace; background:#eee; padding:10px;">${data.extracted_text || 'No text passed the gate.'}</p>
          <p class="${data.gate_passed ? 'gate-pass' : 'gate-fail'}">Gatekeeper Passed: ${data.gate_passed} (Avg: ${data.avg_confidence}%)</p>
          <div class="thumb-row">
            <img src="data:image/png;base64,${data.preprocessed_b64}" title="Preprocessed">
            <img src="data:image/png;base64,${data.annotated_b64}" title="Annotated (Green/Red)">
          </div>
        `;
      } else {
        const keptHtml = data.kept.map(k => `<span class="gate-pass">${k.label} (${k.confidence}%)</span>`).join('<br>');
        const dropHtml = data.dropped.map(d => `<span class="gate-fail">${d.label} (${d.confidence}%)</span>`).join('<br>');
        resBox.innerHTML = `
          <h3>Detection Results</h3>
          <img src="data:image/png;base64,${data.image_b64}" style="max-width:100%; border:1px solid #ccc; margin-bottom:10px;">
          <div style="display:flex; justify-content:space-between;">
            <div><h4>Kept (≥80%)</h4>${keptHtml || 'None'}</div>
            <div><h4>Dropped (<80%)</h4>${dropHtml || 'None'}</div>
          </div>
        `;
      }
      resBox.style.display = 'block';
    } catch(err) {
      alert("Error processing image.");
    } finally {
      btn.disabled = false;
      btn.innerText = type === 'ocr' ? "Run OCR Scan" : "Run Object Detection";
    }
  }
</script>
</body>
</html>
"""

# ---------------------------------------------------------------------------
# API ROUTES (LINKING TO THE SEPARATE FILES)
# ---------------------------------------------------------------------------
@app.route("/")
def home():
    return PAGE_HTML

@app.route("/api/ocr", methods=["POST"])
def api_ocr():
    if "image" not in request.files: 
        return jsonify({"error": "No image uploaded"}), 400
    file = request.files["image"]
    file_bytes = np.frombuffer(file.read(), np.uint8)
    bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    
    # TRY-EXCEPT එකක් දැම්මා හරියටම Error එක බලාගන්න
    try:
        result = ocr_recognition.process_image_ocr(bgr)
        return jsonify(result)
    except Exception as e:
        print("OCR ERROR:", str(e)) # Terminal එකේ පෙනෙයි
        return jsonify({"error": f"OCR Error: {str(e)}"}), 500

@app.route("/api/detect", methods=["POST"])
def api_detect():
    if "image" not in request.files: return jsonify({"error": "No image uploaded"}), 400
    file = request.files["image"]
    file_bytes = np.frombuffer(file.read(), np.uint8)
    bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    
    # CALLING object_detection.py
    try:
        result = object_detection.process_image_detection(bgr)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True, port=5000)