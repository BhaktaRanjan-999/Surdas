import cv2 
import time
import torch
from ultralytics import YOLO
import logging
from logging.handlers import RotatingFileHandler
import json
import csv
import os
import subprocess

# ================== CONFIG ==================
KNOWN_WIDTH_METERS = 0.5
FOCAL_LENGTH = 600
SPEECH_INTERVAL = 5
CONF_THRESHOLD = 0.5
MAX_DISTANCE = 3.0
IMG_SIZE = 416

# ================== DEVICE ==================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# ================== MODEL ==================
model = YOLO("yolov8n.pt")
model.to(device)
torch.backends.cudnn.benchmark = True

# ================== LOGGING SETUP ==================
if not os.path.exists("logs"):
    os.makedirs("logs")

log_formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

log_handler = RotatingFileHandler(
    "logs/system.log",
    maxBytes=5_000_000,
    backupCount=5
)

log_handler.setFormatter(log_formatter)

logger = logging.getLogger("NavigationLogger")
logger.setLevel(logging.INFO)
logger.addHandler(log_handler)

logger.info("System Initialized")
logger.info(f"Device: {device}")

json_log_file = open("logs/detections.jsonl", "a")

csv_path = "logs/detections.csv"
csv_exists = os.path.isfile(csv_path)
csv_file = open(csv_path, "a", newline="")
csv_writer = csv.writer(csv_file)

if not csv_exists:
    csv_writer.writerow([
        "timestamp",
        "class",
        "distance_m",
        "confidence",
        "direction",
        "fps",
        "frame_number"
    ])

# ================== CAMERA STREAM (LAPTOP) ==================
def open_stream():
    cap = cv2.VideoCapture(0)  # 0 = default webcam
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap

cap = open_stream()

# ================== WINDOWS NATIVE TTS ==================
def speak(text):
    safe_text = text.replace("'", "")
    command = f"""
    Add-Type -AssemblyName System.Speech;
    $speak = New-Object System.Speech.Synthesis.SpeechSynthesizer;
    $speak.Speak('{safe_text}');
    """
    subprocess.Popen(
        ["powershell", "-Command", command],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )

# ================== HELPERS ==================
def get_distance(pixel_width):
    if pixel_width <= 0:
        return 999
    return (KNOWN_WIDTH_METERS * FOCAL_LENGTH) / pixel_width

def get_direction(center_x, frame_width):
    left = frame_width * 0.33
    right = frame_width * 0.66

    if center_x < left:
        return "Move Right"
    elif center_x > right:
        return "Move Left"
    else:
        return "Stop"

# ================== MAIN LOOP ==================
print("🚀 Navigation Assistant Running (Laptop Camera Mode)")

last_speech_time = 0.0
last_valid_message = None
last_valid_data = None

fps_timer = time.time()
frame_count = 0
current_fps = 0
frame_number = 0

while True:
    success, frame = cap.read()

    if not success:
        logger.warning("Camera not accessible. Retrying...")
        time.sleep(0.5)
        cap = open_stream()
        continue

    frame = cv2.flip(frame, 1)  # mirror view (optional)

    frame_number += 1
    frame_h, frame_w = frame.shape[:2]

    results = model(
        frame,
        imgsz=IMG_SIZE,
        conf=CONF_THRESHOLD,
        device=device,
        half=True if device == "cuda" else False,
        verbose=False
    )

    closest_distance = 999
    current_message = None
    current_data = None

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            width = x2 - x1
            dist = get_distance(width)

            if dist > MAX_DISTANCE:
                continue

            if dist < closest_distance:
                closest_distance = dist
                center_x = x1 + width // 2
                direction = get_direction(center_x, frame_w)
                class_name = model.names[int(box.cls[0])]
                confidence = float(box.conf[0])

                current_message = f"{class_name} ahead. {dist:.1f} meters. {direction}"

                current_data = {
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "class": class_name,
                    "distance_m": round(dist, 2),
                    "confidence": round(confidence, 3),
                    "direction": direction,
                    "fps": current_fps,
                    "frame_number": frame_number
                }

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(frame,
                        f"{model.names[int(box.cls[0])]} {dist:.1f}m",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 255),
                        2)

    # Update detection state
    if current_message:
        last_valid_message = current_message
        last_valid_data = current_data
    else:
        last_valid_message = None

    # -------- SPEECH --------
    now = time.time()

    if last_valid_message and (now - last_speech_time > SPEECH_INTERVAL):

        speak(last_valid_message)
        logger.info(f"Speech: {last_valid_message}")

        json_log_file.write(json.dumps(last_valid_data) + "\n")
        json_log_file.flush()

        csv_writer.writerow([
            last_valid_data["timestamp"],
            last_valid_data["class"],
            last_valid_data["distance_m"],
            last_valid_data["confidence"],
            last_valid_data["direction"],
            last_valid_data["fps"],
            last_valid_data["frame_number"]
        ])
        csv_file.flush()

        last_speech_time = now

    # -------- FPS --------
    frame_count += 1
    if time.time() - fps_timer >= 1:
        current_fps = frame_count
        logger.info(f"FPS: {current_fps}")
        frame_count = 0
        fps_timer = time.time()

    cv2.imshow("Navigation Assistant", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ================== CLEAN EXIT ==================
cap.release()
cv2.destroyAllWindows()
json_log_file.close()
csv_file.close()
logger.info("System Shutdown")