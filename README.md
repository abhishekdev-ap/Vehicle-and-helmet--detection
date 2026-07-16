# 🚦 AI-Powered Traffic Watchdog System (Offline Edge PoC)

The **AI-Powered Traffic Watchdog System** is an offline, edge-computing computer vision solution designed to automate traffic enforcement using wearable technology. Instead of relying on expensive stationary cameras or costly cloud infrastructures, this system scans camera frames in real-time, identifies safety violations (missing helmets), localizes license plates, and logs infraction records natively—all running at 30+ FPS on local hardware with ₹0 operating costs.

---

## 🏗️ Core Architecture & Pipeline

```mermaid
flowchart TD
    A[📹 Camera Input] --> B[💾 NumPy Volatile RAM Buffer]
    B --> C[🧠 YOLOv8 Helmet Detector]
    B --> D[🧠 YOLOv8 Plate Detector]
    C -->|Detects Box| E{Violation Detected?}
    E -->|No| A
    E -->|Yes: Stably visible| F[✂️ Tight Plate Box Crop]
    D -->|Coordinates| F
    F --> G[⚙️ Image Preprocessing Filters]
    G --> H[🔍 Local EasyOCR Text Reader]
    H --> I[💾 Save Binarized JPEG & JSON Record]
    I --> J[✉️ Async Thread: Gmail SMTP Alert]
    J --> K[📬 Inbox Notification]
    K --> A
```

---

## ✨ Key Features

* **Dual-YOLOv8 Edge Pipeline**:
  * **Helmet Detection**: Fine-tuned YOLOv8 Nano model (`helmet_yolov8n.pt`) detects riders with helmets (Green Bounding Box) and without helmets (Red Bounding Box).
  * **License Plate Localization**: Tracks vehicle registration plates in real-time (Yellow Bounding Box) using a custom weights model (`plate_yolov8n.pt`).
* **Overlap Suppression Filter (NMS)**:
  * Eliminates false positives by geometrically checking overlapping boxes. If a violation box (`no_helmet`) overlaps a validated `helmet` box by more than 25%, the violation is automatically suppressed.
* **OCR Preprocessing Boost**:
  * Prior to character recognition, the cropped license plate image is converted to Grayscale, binarized with **Otsu's Thresholding**, and upscaled 2x using **Cubic Interpolation** to maximize EasyOCR read accuracy.
* **100% Offline Capability**:
  * No cloud APIs or LLM billing costs. Once pre-trained models are downloaded on the first run, the system is fully functional without any internet connection.
* **Volatile RAM Frame Buffer**:
  * Frames are processed as transient arrays in RAM to protect system SSD/Flash storage from continuous write wear. Detections are saved to disk *only* when an infraction is verified.
* **Asynchronous Alert Delivery**:
  * Scanning, OCR processing, and email alerts run on separate background threads, keeping the live camera stream perfectly smooth.

---

## 📂 Project Structure

```text
ai-helmet-watchdog/
├── main.py                  # Core edge loops, model loading, and OpenCV HUD UI
├── reporter.py              # Violation logger, markdown writer, and SMTP background mail worker
├── requirements.txt         # Core dependencies (Ultralytics YOLO, EasyOCR, OpenCV, etc.)
├── PROJECT_EXPLANATION.md   # Presentation overview & flowcharts for project defense
├── helmet_yolov8n.pt        # YOLOv8 weights for helmet classification (Auto-downloaded)
├── plate_yolov8n.pt         # YOLOv8 weights for plate localization (Auto-downloaded)
├── .env                     # Local SMTP server & recipient config (Gmail App Password)
└── violations/              # Output logs, reports, and evidence photos
    ├── report.md            # Markdown table of violations
    ├── violations_log.json  # Comprehensive machine-readable infractions JSON
    └── violation_*.jpg      # High-contrast captured evidence images
```

---

## ⚙️ Setup & Installation

### 1. Prerequisites
Ensure you have **Python 3.10+** (verified on Python 3.14.2) and a working webcam.

### 2. Configure Virtual Environment
Clone the repository, navigate to the directory, and set up your python virtual environment:
```bash
cd ai-helmet-watchdog
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Setup Environment Variables (`.env`)
Create a `.env` file in the root folder to configure SMTP email notifications:
```ini
SENDER_EMAIL=your-sender-gmail@gmail.com
SENDER_PASSWORD=your-16-character-gmail-app-password
RECEIVER_EMAIL=recipient-email@gmail.com
```
*Note: The password must be a 16-character Google App Password (spaces omitted).*

---

## 🚦 How to Run

Activate your environment and start the application:
```bash
source .venv/bin/activate
python3 main.py
```
*(On first boot, the system will download the YOLO models (~18MB total) and the EasyOCR English models (~100MB) automatically. Subsequent runs are fully local/offline).*

### 🎮 Keyboard Controls inside UI Frame:
* **`[SPACE]`**: Manually triggers OCR plate recognition on the current frame if a violation is present. If the road is clear, it displays a green compliance confirmation panel.
* **`[A]`**: Toggles **Auto-Trigger Mode**. In this mode, the system automatically logs violations and emails tickets when a violation is stably visible for ~12 frames.
* **`[Q]`**: Quits the camera loop and exits cleanly.
