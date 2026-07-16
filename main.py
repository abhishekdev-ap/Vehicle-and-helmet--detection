import os
import sys
import time
import threading
import datetime
import urllib.request
import re
import cv2
from PIL import Image
from dotenv import load_dotenv
from ultralytics import YOLO
import easyocr

import ssl
ssl._create_default_https_context = ssl._create_unverified_context

# Local Import
from reporter import ViolationReporter

# Load environment variables
load_dotenv()

# Setup Local Weights paths
WORKSPACE_DIR = os.path.dirname(os.path.abspath(__file__))

HELMET_MODEL_PATH = os.path.join(WORKSPACE_DIR, "helmet_yolov8n.pt")
HELMET_MODEL_URL = "https://huggingface.co/iam-tsr/yolov8n-helmet-detection/resolve/main/best.pt"

PLATE_MODEL_PATH = os.path.join(WORKSPACE_DIR, "plate_yolov8n.pt")
PLATE_MODEL_URL = "https://huggingface.co/Koushim/yolov8-license-plate-detection/resolve/main/best.pt"

# Download helmet model if not present locally
if not os.path.exists(HELMET_MODEL_PATH):
    print("\n-----------------------------------------------------------")
    print("📥 Downloading YOLOv8 Helmet Detection Model (approx. 12MB)...")
    print("-----------------------------------------------------------")
    try:
        import requests
        import urllib3
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        
        response = requests.get(HELMET_MODEL_URL, verify=False, stream=True)
        response.raise_for_status()
        with open(HELMET_MODEL_PATH, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        print("✅ Helmet model download completed successfully!")
    except Exception as e:
        print(f"🚨 ERROR downloading helmet model: {e}")
        print("Please check your internet connection or download it manually.")
        sys.exit(1)

# Download plate model if not present locally
if not os.path.exists(PLATE_MODEL_PATH):
    print("\n-----------------------------------------------------------")
    print("📥 Downloading YOLOv8 License Plate Detector (approx. 6MB)...")
    print("-----------------------------------------------------------")
    try:
        import requests
        import urllib3
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        
        response = requests.get(PLATE_MODEL_URL, verify=False, stream=True)
        response.raise_for_status()
        with open(PLATE_MODEL_PATH, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        print("✅ License plate model download completed successfully!")
    except Exception as e:
        print(f"🚨 ERROR downloading plate model: {e}")
        print("Please check your internet connection or download it manually.")
        sys.exit(1)

# Initialize local YOLOv8 and EasyOCR
print("\n⚙️ Loading Local YOLOv8 Helmet Detector...")
helmet_model = YOLO(HELMET_MODEL_PATH)

print("⚙️ Loading Local YOLOv8 License Plate Detector...")
plate_model = YOLO(PLATE_MODEL_PATH)

print("⚙️ Loading Local EasyOCR Engine (CPU mode)...")
# EasyOCR will download detection/recognition models (approx. 100MB) on first run if not present
ocr_reader = easyocr.Reader(['en'], gpu=False)
print("✅ Local engines loaded successfully!\n")

# Global State for Async Verification
verification_lock = threading.Lock()
verification_active = False
verification_result = None

def run_local_verification(frame_to_verify, best_conf):
    """
    Locates the license plate using YOLOv8, crops it, preprocesses it, and extracts text via EasyOCR.
    Executed in a background thread to prevent camera stream freezing.
    """
    global verification_active, verification_result
    
    try:
        print("[YOLOv8 Plate] Locating vehicle license plate...")
        plate_results = plate_model.predict(source=frame_to_verify, conf=0.25, verbose=False)
        plate_boxes = plate_results[0].boxes
        
        license_plate = "None"
        
        if len(plate_boxes) > 0:
            # Sort boxes by confidence to get the best match
            best_plate_box = max(plate_boxes, key=lambda b: float(b.conf[0]))
            x1, y1, x2, y2 = map(int, best_plate_box.xyxy[0])
            h_img, w_img, _ = frame_to_verify.shape
            
            # Pad the crop slightly (10%) to ensure characters on the edges are not cut off
            pad_w = int((x2 - x1) * 0.10)
            pad_h = int((y2 - y1) * 0.10)
            cx1 = max(0, x1 - pad_w)
            cy1 = max(0, y1 - pad_h)
            cx2 = min(w_img, x2 + pad_w)
            cy2 = min(h_img, y2 + pad_h)
            
            plate_crop = frame_to_verify[cy1:cy2, cx1:cx2]
            
            # --- Preprocessing for OCR Accuracy Boost ---
            gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
            thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
            resized = cv2.resize(thresh, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            
            print("[EasyOCR] Scanning tightly cropped preprocessed license plate...")
            ocr_results = ocr_reader.readtext(resized)
            
            for bbox, text, conf in ocr_results:
                # Clean and normalize text
                clean_text = re.sub(r'[^A-Z0-9]', '', text.upper())
                # Match standard license plate patterns (like Indian registration or fallback length 5-10)
                if re.match(r'^[A-Z]{2}\d{2}[A-Z]{1,2}\d{4}$', clean_text):
                    license_plate = clean_text
                    break
                elif re.match(r'^[A-Z0-9]{5,10}$', clean_text) and any(c.isdigit() for c in clean_text) and any(c.isalpha() for c in clean_text):
                    license_plate = clean_text
        else:
            print("[YOLOv8 Plate] No license plate detected by the model in the frame. Falling back to bottom 40% crop.")
            # Fallback to bottom 40% crop if YOLOv8 plate detector missed it (e.g. edge case)
            h_img, w_img, _ = frame_to_verify.shape
            crop_y = int(h_img * 0.60)
            plate_region = frame_to_verify[crop_y:h_img, 0:w_img]
            
            gray = cv2.cvtColor(plate_region, cv2.COLOR_BGR2GRAY)
            thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
            resized = cv2.resize(thresh, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            
            ocr_results = ocr_reader.readtext(resized)
            for bbox, text, conf in ocr_results:
                clean_text = re.sub(r'[^A-Z0-9]', '', text.upper())
                if re.match(r'^[A-Z]{2}\d{2}[A-Z]{1,2}\d{4}$', clean_text):
                    license_plate = clean_text
                    break
                elif re.match(r'^[A-Z0-9]{5,10}$', clean_text) and any(c.isdigit() for c in clean_text) and any(c.isalpha() for c in clean_text):
                    license_plate = clean_text
                    
        reasoning = (
            f"Offline YOLOv8 validation: Identified safety compliance violation (Class 1: no_helmet) "
            f"with {int(best_conf * 100)}% model confidence. Local plate detector & OCR isolated license plate: {license_plate}."
        )
        
        verification_result = {
            "success": True,
            "infraction_detected": True,
            "confidence_score": int(best_conf * 100),
            "violation_type": "Missing Helmet",
            "license_plate": license_plate,
            "reasoning": reasoning,
            "frame": frame_to_verify
        }
    except Exception as e:
        verification_result = {
            "success": False,
            "error": str(e)
        }
    finally:
        with verification_lock:
            verification_active = False

def draw_wrapped_text(img, text, x, y, max_width, line_height=22, font=cv2.FONT_HERSHEY_SIMPLEX, scale=0.45, color=(255, 255, 255), thickness=1):
    """
    Wraps text to fit within a maximum width and draws it line-by-line.
    """
    words = text.split(' ')
    lines = []
    current_line = ""
    for word in words:
        test_line = current_line + " " + word if current_line else word
        (w, h), _ = cv2.getTextSize(test_line, font, scale, thickness)
        if w < max_width:
            current_line = test_line
        else:
            lines.append(current_line)
            current_line = word
    if current_line:
        lines.append(current_line)
        
    for i, line in enumerate(lines):
        cv2.putText(img, line, (x, y + i * line_height), font, scale, color, thickness)

def main():
    global verification_active, verification_result
    
    # Initialize reporter
    reporter = ViolationReporter()
    
    # Initialize Camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("🚨 ERROR: Could not access FaceTime camera (device 0).")
        sys.exit(1)
        
    # Set standard resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 800)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 600)
    
    print("\n-----------------------------------------------------------")
    print("🚦 AI-Powered Traffic Watchdog System (Offline PoC) Initiated")
    print("-----------------------------------------------------------")
    print("- Edge Engines: YOLOv8 Helmet Detector & YOLOv8 Plate Detector active (Local CPU).")
    print("- OCR Reader: EasyOCR active (Local CPU).")
    print("- Cloud API: Disabled (Zero Billing mode active).")
    print("\nControls:")
    print("  [SPACE] - Manually trigger OCR Plate Recognition on current frame if violation exists")
    print("  [A]     - Toggle Auto-Trigger Mode (scans and emails alerts automatically)")
    print("  [Q]     - Quit System")
    print("-----------------------------------------------------------\n")
    
    # State tracking variables
    system_status = "scanning"  # scanning, verifying, verified, cleared
    status_timer = 0
    display_data = None
    auto_trigger_enabled = False  # Disabled by default to protect free disk space/mail quota
    
    consecutive_violation_frames = 0
    cooldown_seconds = 12.0
    last_trigger_time = 0.0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break
            
        # Flip frame horizontally for a more natural mirror view (Mac camera standard)
        frame = cv2.flip(frame, 1)
        height, width, _ = frame.shape
        display_frame = frame.copy()
        
        # ----------------------------------------------------
        # PHASE 3: Local YOLOv8 Object Detection
        # ----------------------------------------------------
        # Run YOLOv8 helmet model inference on the frame (verbose=False avoids console flood)
        helmet_results = helmet_model.predict(source=frame, conf=0.25, verbose=False)
        helmet_boxes = helmet_results[0].boxes
        
        # Run YOLOv8 license plate model inference on the frame
        plate_results = plate_model.predict(source=frame, conf=0.30, verbose=False)
        plate_boxes = plate_results[0].boxes
        
        # Check if a violation (no_helmet) is currently in view
        violation_detected = False
        best_violation_conf = 0.0
        
        # Separate detections into helmets and no-helmet candidates
        detected_helmets = []
        raw_no_helmets = []
        
        for box in helmet_boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            
            # Class 0: Helmet, Class 1: No Helmet (Violation)
            if cls == 0 and conf >= 0.30:  # Be generous in accepting helmet presence
                detected_helmets.append((x1, y1, x2, y2, conf))
            elif cls == 1 and conf >= 0.55:  # Require higher confidence for violations to suppress false reports
                raw_no_helmets.append((x1, y1, x2, y2, conf))
                
        # Overlap Suppression: If a no_helmet box significantly overlaps with a helmet box, suppress it
        filtered_no_helmets = []
        for nh in raw_no_helmets:
            nh_x1, nh_y1, nh_x2, nh_y2, nh_conf = nh
            overlaps_helmet = False
            
            for h in detected_helmets:
                h_x1, h_y1, h_x2, h_y2, _ = h
                
                # Calculate intersection rectangle
                xA = max(nh_x1, h_x1)
                yA = max(nh_y1, h_y1)
                xB = min(nh_x2, h_x2)
                yB = min(nh_y2, h_y2)
                
                interArea = max(0, xB - xA) * max(0, yB - yA)
                if interArea > 0:
                    nh_area = (nh_x2 - nh_x1) * (nh_y2 - nh_y1)
                    h_area = (h_x2 - h_x1) * (h_y2 - h_y1)
                    # Overlap ratio relative to the smaller bounding box
                    overlap_ratio = interArea / float(min(nh_area, h_area))
                    if overlap_ratio > 0.25:  # Overlap greater than 25% suppresses violation
                        overlaps_helmet = True
                        break
            
            if not overlaps_helmet:
                filtered_no_helmets.append(nh)
                
        # Draw live detection bounding boxes when in scanning mode
        if system_status == "scanning":
            # 1. Draw Helmet Boxes (Green)
            for h in detected_helmets:
                x1, y1, x2, y2, conf = h
                cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(display_frame, f"Helmet: {conf:.0%}", (x1, y1-8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
                
            # 2. Draw Violation Boxes (Red)
            for nh in filtered_no_helmets:
                x1, y1, x2, y2, conf = nh
                cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(display_frame, f"No Helmet (VIOLATION): {conf:.0%}", (x1, y1-8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
                
                violation_detected = True
                if conf > best_violation_conf:
                    best_violation_conf = conf
            
            # 3. Draw License Plate Boxes (Yellow)
            for box in plate_boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                
                cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                cv2.putText(display_frame, f"Plate: {conf:.0%}", (x1, y1-8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            
            # If a violation is stably detected, trigger auto-verification (if enabled)
            if violation_detected:
                consecutive_violation_frames += 1
                if consecutive_violation_frames >= 12:  # Stably visible for ~12 frames
                    if auto_trigger_enabled:
                        current_time = time.time()
                        if current_time - last_trigger_time > cooldown_seconds:
                            print("[YOLOv8 Edge] Auto-triggering local OCR plate recognition...")
                            system_status = "verifying"
                            verification_active = True
                            verification_result = None
                            last_trigger_time = current_time
                            
                            # Start background OCR thread
                            threading.Thread(target=run_local_verification, args=(frame.copy(), best_violation_conf), daemon=True).start()
            else:
                consecutive_violation_frames = max(0, consecutive_violation_frames - 1)
                
        # ----------------------------------------------------
        # STATE MANAGEMENT & UI OVERLAYS
        # ----------------------------------------------------
        if system_status == "scanning":
            # Pulsating scan line
            scan_y = int((time.time() * 250) % height)
            cv2.line(display_frame, (0, scan_y), (width, scan_y), (0, 255, 0), 1)
            
            # Status Header Banner
            cv2.rectangle(display_frame, (0, 0), (width, 50), (10, 30, 10), -1)
            cv2.putText(display_frame, "AI TRAFFIC WATCHDOG (Offline PoC)", (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Subtitle/Status indicator
            if auto_trigger_enabled:
                cv2.rectangle(display_frame, (width - 250, 10), (width - 15, 40), (0, 200, 0), -1)
                cv2.putText(display_frame, "EDGE: AUTO-TRIGGER ACTIVE", (width - 240, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2)
            else:
                cv2.rectangle(display_frame, (width - 250, 10), (width - 15, 40), (255, 150, 0), -1)
                cv2.putText(display_frame, "EDGE: MANUAL MODE (Press A)", (width - 245, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2)
            
            # Footer instructions
            cv2.rectangle(display_frame, (0, height - 35), (width, height), (15, 15, 15), -1)
            cv2.putText(display_frame, "Press [SPACE] to verify plate | Press [A] to toggle Auto-Trigger | Press [Q] to quit", (15, height - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1)
            
        elif system_status == "verifying":
            # Dim the screen to draw attention to loading state
            overlay = display_frame.copy()
            cv2.rectangle(overlay, (0, 0), (width, height), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.4, display_frame, 0.6, 0, display_frame)
            
            # Verification Header Banner
            cv2.rectangle(display_frame, (0, 0), (width, 50), (50, 20, 10), -1)
            cv2.putText(display_frame, "AI TRAFFIC WATCHDOG (Offline PoC)", (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Verifying indicator
            cv2.rectangle(display_frame, (width - 240, 10), (width - 15, 40), (255, 100, 0), -1)
            cv2.putText(display_frame, "OCR: EXTRACTING PLATE", (width - 228, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            
            # Centered pulsating verification message
            pulse = int((abs(time.time() % 1.0 - 0.5) * 2) * 50) + 180
            cv2.putText(display_frame, "READING VEHICLE PLATE...", (width // 2 - 190, height // 2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (pulse, pulse, 255), 2)
            cv2.putText(display_frame, "Running Local EasyOCR Model", (width // 2 - 125, height // 2 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
            
            # Check async result
            with verification_lock:
                if not verification_active and verification_result is not None:
                    res = verification_result
                    verification_result = None
                    
                    if res.get("success"):
                        display_data = res
                        status_timer = time.time() + 4.5  # Display results for 4.5s
                        
                        # Print detailed results to terminal console for prompt feedback
                        print("\n------------------------------------------------")
                        print("📡 Local OCR Verification Completed")
                        print("------------------------------------------------")
                        print(f"Infraction Detected : {res['infraction_detected']}")
                        print(f"Violation Type      : {res['violation_type']}")
                        print(f"License Plate       : {res['license_plate']}")
                        print(f"Confidence Score    : {res['confidence_score']}%")
                        print(f"Reasoning           : {res['reasoning']}")
                        print("------------------------------------------------\n")
                        
                        # Log infraction to disk and markdown
                        reporter.log_violation(
                            res["frame"],
                            res["violation_type"],
                            res["confidence_score"],
                            res["reasoning"],
                            res["license_plate"]
                        )
                        system_status = "verified"
                    else:
                        print(f"Error in OCR verification: {res.get('error')}")
                        system_status = "scanning"
                        
        elif system_status in ["verified", "cleared"]:
            # Dim background frame slightly
            overlay = display_frame.copy()
            cv2.rectangle(overlay, (0, 0), (width, height), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.2, display_frame, 0.8, 0, display_frame)
            
            # Display Header
            cv2.rectangle(display_frame, (0, 0), (width, 50), (10, 10, 10), -1)
            cv2.putText(display_frame, "AI TRAFFIC WATCHDOG (Offline PoC)", (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            if system_status == "verified":
                # Red alert panel
                cv2.rectangle(display_frame, (20, height - 165), (width - 20, height - 20), (15, 15, 150), -1)  # Navy/red background
                cv2.rectangle(display_frame, (20, height - 165), (width - 20, height - 20), (0, 0, 255), 2)  # Red border
                
                cv2.putText(display_frame, "🚨 TRAFFIC VIOLATION DETECTED", (40, height - 135), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
                cv2.putText(display_frame, f"Type: {display_data['violation_type']} | Plate: {display_data['license_plate']}", (40, height - 110), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
                cv2.putText(display_frame, f"Confidence: {display_data['confidence_score']}%", (width - 220, height - 135), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
                
                # Reasoning
                draw_wrapped_text(display_frame, f"Reasoning: {display_data['reasoning']}", 40, height - 80, width - 80)
                
                # Live ticket alert on right corner
                cv2.rectangle(display_frame, (width - 240, 10), (width - 15, 40), (0, 0, 200), -1)
                cv2.putText(display_frame, "TICKET GENERATED", (width - 222, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                
            elif system_status == "cleared":
                # Green safe panel
                cv2.rectangle(display_frame, (20, height - 145), (width - 20, height - 20), (15, 80, 15), -1)
                cv2.rectangle(display_frame, (20, height - 145), (width - 20, height - 20), (0, 200, 0), 2)
                
                cv2.putText(display_frame, "✅ SECURE ROADWAY - NO VIOLATIONS", (40, height - 115), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
                cv2.putText(display_frame, f"Plate: {display_data['license_plate']} | Confidence: {display_data['confidence_score']}%", (40, height - 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                # Reasoning
                draw_wrapped_text(display_frame, f"Reasoning: {display_data['reasoning']}", 40, height - 65, width - 80)
                
                # Active scanner sign
                cv2.rectangle(display_frame, (width - 240, 10), (width - 15, 40), (0, 200, 0), -1)
                cv2.putText(display_frame, "CLEARED: SAFE", (width - 215, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
            
            # Transition back to scanning after timer expires
            if time.time() > status_timer:
                system_status = "scanning"
                display_data = None
                consecutive_violation_frames = 0
                
        # Draw the main display window
        cv2.imshow("AI-Powered Traffic Watchdog System (Offline PoC)", display_frame)
        
        # Keystroke Listener
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            print("\nExiting system. Safe riding!")
            break
        elif key == ord('a'):
            if system_status == "scanning":
                auto_trigger_enabled = not auto_trigger_enabled
                print(f"[YOLOv8 Edge] Auto-trigger mode toggled: {auto_trigger_enabled}")
        elif key == ord(' '):
            if system_status == "scanning" and not verification_active:
                if violation_detected:
                    print("[Manual Trigger] Violation found! Capturing frame and triggering OCR...")
                    system_status = "verifying"
                    verification_active = True
                    verification_result = None
                    threading.Thread(target=run_local_verification, args=(frame.copy(), best_violation_conf), daemon=True).start()
                else:
                    # Instant manual cleared overlay if no violation is present
                    print("[Manual Trigger] No violation detected. Roadway is clear.")
                    system_status = "cleared"
                    display_data = {
                        "infraction_detected": False,
                        "confidence_score": 100,
                        "violation_type": "None",
                        "license_plate": "None",
                        "reasoning": "Offline YOLOv8 validation: Perfect safety helmet compliance verified on webcam stream. No infractions found."
                    }
                    status_timer = time.time() + 4.5
                
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
