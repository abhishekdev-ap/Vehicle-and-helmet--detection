# 🚦 AI-Powered Traffic Watchdog System (Offline Edge PoC)
### *Technical Overview & Presentation Guide*

---

## 📝 1. Executive Summary
The **AI-Powered Traffic Watchdog System** is a 100% offline, edge-computing mobility solution designed to automate traffic enforcement using helmet-mounted wearable technology and localized Computer Vision. 

Unlike stationary, expensive traffic cameras with fixed blind spots or costly cloud infrastructures, this system processes video dynamically on a rider’s helmet. As the rider moves through city streets, the system scans the surroundings entirely offline, identifies traffic violations in real time using local neural networks, and automatically logs mathematical proof of infractions onto the local storage device, with optional background email alerts.

---

## 🏗️ 2. Core Architecture (The Hybrid AI Pipeline)

```mermaid
flowchart TD
    A[📹 FaceTime Camera Input] --> B[💾 RAM Ring Buffer numpy matrices]
    B --> C[🧠 Local YOLOv8 Engine CPU]
    C -->|Detects boxes: Class 0/1| D{Violation Detected? no_helmet}
    D -->|No| A
    D -->|Yes: Stably visible for 0.4s| E[✂️ Crop Bottom 40% Plate Region]
    E --> F[🔍 Local EasyOCR Text Reader CPU]
    F --> G[📝 Regex Filter License Plate]
    G --> H[💾 Save Image & Log JSON / Markdown locally]
    H --> I[✉️ Async Thread: Gmail SMTP Alert]
    I --> J[📬 Inbox: Violation Notification Email]
    J --> A
```

---

## 🤖 3. AI & ML Related Concepts Used

### A. Real-Time Object Detection (YOLOv8 - You Only Look Once)
* **What it is**: YOLOv8 is a state-of-the-art object detector that processes images in a single evaluation pass, dividing the image into grids and predicting bounding boxes and class probabilities simultaneously.
* **Why we used it**: We use a tiny, 12MB YOLOv8n (Nano) model fine-tuned for helmet detection. It runs locally on the CPU (e.g., Apple M1) at **30+ FPS**, running entirely offline with zero latency and zero cloud costs.
* **Class Mapping**:
  * **Class 0**: `helmet` (Compliant)
  * **Class 1**: `no_helmet` (Infraction/Violation)

### B. Optical Character Recognition (OCR) via EasyOCR
* **What it is**: A lightweight deep learning-based text recognition tool built on PyTorch that combines a CRAFT detector and a ResNet/LSTM recognizer.
* **Why we used it**: When a helmet violation is confirmed, the program crops the bottom 40% of the frame (where a vehicle plate is expected to be) and runs EasyOCR to natively extract alphanumeric registration plates without relying on the internet.

### C. RAM-Buffered Stream Processing
* **What it is**: Storing video frames temporarily as NumPy matrices in volatile RAM memory rather than writing continuous streams to a physical hard drive.
* **Why we used it**: Writing constant high-definition video feeds would destroy and wear out SSD hard drives. Frames are instantly overwritten in memory, writing to the SSD **only** when a violation is verified.

### D. Deterministic Geometric Rules (Intersection & Filtering)
* **What it is**: Hardcoded logical rules evaluated on bounding box arrays instead of conversational language models.
* **Why we used it**: It completely eliminates AI hallucinations. Decisions are strictly mathematical (based on class index and coordinate geometry), ensuring objective, reliable data.

---

## 📦 4. Key Python Libraries Used

1. **`opencv-python` (`cv2`)**: Manages video stream capture, горизонтальное mirroring, drawing boxes/overlays on the HUD, and saving JPEGs.
2. **`ultralytics`**: Ultralytics' framework to load, run, and parse YOLOv8 object detections locally.
3. **`easyocr`**: PyTorch-based text extraction library used to scan plates offline.
4. **`pillow` (`PIL`)**: Image helper library.
5. **`python-dotenv`**: Loads local email alerts configurations from a hidden `.env` file.
6. **`smtplib` & `email`**: Handles TLS handshakes and email compilation to dispatch background warnings.

---

## 🛠️ 5. Software Engineering Best Practices
* **Zero-Infrastructure Cloud Billing**: Runs at an operating cost of ₹0.
* **Asynchronous Execution**: OCR scans and email alerts are sent using separate daemon threads so that the main camera window never freezes.
