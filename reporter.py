import os
import json
import datetime
import cv2
import smtplib
import threading
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.image import MIMEImage

class ViolationReporter:
    """
    Manages saving cropped frames and logging violations in both
    machine-readable JSON and human-readable Markdown format.
    Also handles sending real-time email alerts via Gmail SMTP.
    """
    def __init__(self, output_dir="violations"):
        # Make path relative to workspace or absolute to avoid current working directory confusion
        self.workspace_dir = os.path.dirname(os.path.abspath(__file__))
        self.output_dir = os.path.join(self.workspace_dir, output_dir)
        os.makedirs(self.output_dir, exist_ok=True)
        self.log_file = os.path.join(self.output_dir, "violations_log.json")
        self.md_file = os.path.join(self.output_dir, "report.md")
        self._initialize_files()

    def _initialize_files(self):
        # Initialize JSON log if it doesn't exist
        if not os.path.exists(self.log_file):
            with open(self.log_file, "w") as f:
                json.dump([], f, indent=4)
        
        # Always rebuild Markdown report from JSON log to ensure schema consistency
        self._rebuild_markdown_report()

    def _rebuild_markdown_report(self):
        try:
            with open(self.log_file, "r") as f:
                log_data = json.load(f)
        except Exception:
            log_data = []

        with open(self.md_file, "w") as f:
            f.write("# 🚨 AI Traffic Watchdog Enforcement Report\n\n")
            f.write("This report logs all traffic violations detected in real-time by the AI-Powered Helmet & Traffic Watchdog System.\n\n")
            f.write(f"**Report Updated On:** {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write("| Timestamp | Logged Image | Violation Type | License Plate | Confidence | Visual reasoning & Evidence |\n")
            f.write("| :--- | :--- | :--- | :--- | :--- | :--- |\n")
            
            for entry in log_data:
                timestamp = entry.get("timestamp", "")
                try:
                    dt = datetime.datetime.fromisoformat(timestamp)
                    readable_time = dt.strftime("%Y-%m-%d %H:%M:%S")
                except Exception:
                    readable_time = timestamp
                
                img_name = entry.get("image_file", "")
                violation_type = entry.get("violation_type", "None")
                license_plate = entry.get("license_plate", "None")
                confidence_score = entry.get("confidence_score", 0)
                reasoning = entry.get("reasoning", "")
                
                f.write(f"| {readable_time} | ![{violation_type}]({img_name}) | **{violation_type}** | `{license_plate}` | {confidence_score}% | {reasoning} |\n")

    def _send_smtp_email(self, violation_type, confidence_score, reasoning, license_plate, img_path):
        sender = os.environ.get("SENDER_EMAIL")
        password = os.environ.get("SENDER_PASSWORD")
        receiver = os.environ.get("RECEIVER_EMAIL")
        
        if not sender or not password or not receiver:
            print("[ViolationReporter] SMTP credentials missing in .env. Skipping email alert.")
            return

        print("[ViolationReporter] Connecting to Gmail SMTP server...")
        try:
            # Create message container
            msg = MIMEMultipart("related")
            msg["Subject"] = f"🚨 AI WATCHDOG TICKET: {violation_type} (Plate: {license_plate})"
            msg["From"] = sender
            msg["To"] = receiver

            # Write HTML Body
            html_body = f"""
            <html>
              <body style="font-family: Arial, sans-serif; line-height: 1.6; color: #333;">
                <h2 style="color: #d9534f;">🚨 Traffic Violation Notification</h2>
                <p>A safety infraction was captured by the AI Traffic Watchdog System.</p>
                <table border="0" cellpadding="8" style="background-color: #f9f9f9; border-collapse: collapse; margin-bottom: 20px;">
                  <tr><td><strong>Violation Type:</strong></td><td><span style="color: #d9534f; font-weight: bold;">{violation_type}</span></td></tr>
                  <tr><td><strong>License Plate:</strong></td><td><code>{license_plate}</code></td></tr>
                  <tr><td><strong>Confidence Score:</strong></td><td>{confidence_score}%</td></tr>
                  <tr><td><strong>Evidence/Reasoning:</strong></td><td>{reasoning}</td></tr>
                </table>
                <p>Please review the attached evidence photo below.</p>
                <br/>
                <img src="cid:evidence_image" style="max-width: 600px; border: 2px solid #d9534f; border-radius: 5px;"/>
              </body>
            </html>
            """
            
            msg_alternative = MIMEMultipart("alternative")
            msg.attach(msg_alternative)
            msg_alternative.attach(MIMEText(html_body, "html"))

            # Embed Visual Evidence Image
            if img_path and os.path.exists(img_path):
                with open(img_path, "rb") as img_file:
                    mime_img = MIMEImage(img_file.read())
                    mime_img.add_header("Content-ID", "<evidence_image>")
                    mime_img.add_header("Content-Disposition", "inline", filename=os.path.basename(img_path))
                    msg.attach(mime_img)

            # Establish SMTP TLS connection and Send
            server = smtplib.SMTP("smtp.gmail.com", 587)
            server.starttls()
            server.login(sender, password)
            server.sendmail(sender, receiver, msg.as_string())
            server.quit()
            
            print(f"[ViolationReporter] Email notification successfully sent via Gmail SMTP to {receiver}!")
        except Exception as e:
            print(f"[ViolationReporter] Error sending email via SMTP: {e}")

    def log_violation(self, frame, violation_type, confidence_score, reasoning, license_plate="None"):
        """
        Saves the violation image, appends the entry to the JSON log, 
        and updates the Markdown ticket report.
        """
        now = datetime.datetime.now()
        timestamp_str = now.strftime("%Y%m%d_%H%M%S")
        img_name = f"violation_{timestamp_str}.jpg"
        img_path = os.path.join(self.output_dir, img_name)
        
        # Save cropped frame image to disk
        cv2.imwrite(img_path, frame)
        
        # 1. Update JSON log
        try:
            with open(self.log_file, "r") as f:
                log_data = json.load(f)
        except Exception:
            log_data = []

        entry = {
            "timestamp": now.isoformat(),
            "image_file": img_name,
            "violation_type": violation_type,
            "confidence_score": confidence_score,
            "license_plate": license_plate,
            "reasoning": reasoning
        }
        log_data.append(entry)

        with open(self.log_file, "w") as f:
            json.dump(log_data, f, indent=4)

        # 2. Update Markdown report (append the entry)
        readable_time = now.strftime("%Y-%m-%d %H:%M:%S")
        with open(self.md_file, "a") as f:
            f.write(f"| {readable_time} | ![{violation_type}]({img_name}) | **{violation_type}** | `{license_plate}` | {confidence_score}% | {reasoning} |\n")
            
        print(f"[ViolationReporter] Violation saved: {violation_type} (Plate: {license_plate}, {confidence_score}%) in {img_path}")
        
        # 3. Trigger email notification via SMTP in a background thread
        if os.environ.get("SENDER_EMAIL") and os.environ.get("SENDER_PASSWORD") and os.environ.get("RECEIVER_EMAIL"):
            print("[ViolationReporter] Dispatching email alert via SMTP (asynchronously)...")
            threading.Thread(
                target=self._send_smtp_email,
                args=(violation_type, confidence_score, reasoning, license_plate, img_path),
                daemon=True
            ).start()
            
        return img_path
