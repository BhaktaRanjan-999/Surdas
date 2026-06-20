import os
import cv2
import time
import json
import torch
import requests
import threading
import numpy as np
from flask import Flask, render_template, Response, jsonify, request, send_file
from ultralytics import YOLO

app = Flask(__name__)

# Constants for physical calculations
KNOWN_WIDTH_METERS = 0.5  # Standard width of common obstacles
FOCAL_LENGTH = 600        # Focal length of the ESP32-CAM lens

# Shared configuration (ESP32 Stream Only)
CONFIG_FILE = "dashboard_settings.json"
DEFAULT_CONFIG = {
    "stream_url": "http://192.168.4.1/stream",
    "yolo_model": "yolov8n.pt",
    "conf_threshold": 0.4,
    "enable_ai": True,
    "safety_distance": 1.8
}

config = DEFAULT_CONFIG.copy()

def load_config():
    global config
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r") as f:
                loaded = json.load(f)
                config.update(loaded)
        except Exception as e:
            print(f"Error loading config: {e}")
    else:
        save_config()

def save_config():
    try:
        with open(CONFIG_FILE, "w") as f:
            json.dump(config, f, indent=4)
    except Exception as e:
        print(f"Error saving config: {e}")

load_config()

# Global state variables
latest_frame = None
latest_processed_frame = None
frame_lock = threading.Lock()

telemetry_data = {
    "status": "Connecting",
    "fps": 0,
    "latency_ms": 0,
    "current_command": "Path Clear",
    "detections": [],
    "logs": []
}
telemetry_lock = threading.Lock()

# Navigation logs history
detection_logs = []

def add_log_event(class_name, distance, direction, command):
    global detection_logs
    timestamp = time.strftime("%H:%M:%S")
    event = {
        "timestamp": timestamp,
        "class": class_name,
        "distance": round(distance, 2),
        "direction": direction,
        "command": command
    }
    with telemetry_lock:
        detection_logs.insert(0, event)
        if len(detection_logs) > 20:
            detection_logs.pop()
        telemetry_data["logs"] = detection_logs

# Background ESP32 Camera Processing Thread
class VideoProcessor(threading.Thread):
    def __init__(self):
        super().__init__()
        self.daemon = True
        self.running = True
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading YOLO model '{config['yolo_model']}' on device '{self.device}'...")
        self.model = YOLO(config["yolo_model"])
        self.model.to(self.device)

    def run(self):
        global latest_frame, latest_processed_frame
        
        while self.running:
            url = config["stream_url"]
            print(f"Connecting to ESP32-CAM stream: {url}")
            
            with telemetry_lock:
                telemetry_data["status"] = "Connecting"
            
            try:
                # Open HTTP connection to ESP32 stream
                response = requests.get(url, stream=True, timeout=10)
                if response.status_code != 200:
                    raise Exception(f"ESP32-CAM returned HTTP {response.status_code}")
                
                with telemetry_lock:
                    telemetry_data["status"] = "Connected"
                    
                bytes_data = b''
                fps_start = time.time()
                fps_count = 0
                
                for chunk in response.iter_content(chunk_size=4096):
                    if not self.running or config["stream_url"] != url:
                        break
                    bytes_data += chunk
                    
                    # Robust search for JPEG frame boundaries
                    a = bytes_data.find(b'\xff\xd8') # JPEG Start
                    if a != -1:
                        # Find ending boundary occurring AFTER the starting byte
                        b = bytes_data.find(b'\xff\xd9', a) # JPEG End
                        if b != -1:
                            jpg = bytes_data[a:b+2]
                            bytes_data = bytes_data[b+2:]
                            
                            frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                            if frame is not None:
                                self.process_and_update(frame)
                                fps_count += 1
                                
                                if time.time() - fps_start >= 1.0:
                                    with telemetry_lock:
                                        telemetry_data["fps"] = fps_count
                                    fps_count = 0
                                    fps_start = time.time()
                                    
            except Exception as e:
                print(f"ESP32-CAM connection error: {e}. Retrying in 2 seconds...")
                with telemetry_lock:
                    telemetry_data["status"] = "Disconnected"
                    telemetry_data["fps"] = 0
                
                # Reset frames on disconnect so UI updates
                with frame_lock:
                    latest_frame = None
                    latest_processed_frame = None
                
                time.sleep(2)

    def process_and_update(self, frame):
        global latest_frame, latest_processed_frame
        
        with frame_lock:
            latest_frame = frame.copy()
            
        start_inference = time.time()
        h_orig, w_orig = frame.shape[:2]
        processed_frame = frame.copy()
        
        current_detections = []
        current_command = "Path Clear"
        
        if config["enable_ai"]:
            results = self.model(
                frame,
                conf=config["conf_threshold"],
                verbose=False,
                device=self.device
            )
            
            closest_dist = 999.0
            closest_detection = None
            closest_direction = "Center"
            
            for box in results[0].boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls_idx = int(box.cls[0])
                conf = float(box.conf[0])
                class_name = self.model.names[cls_idx]
                
                box_width = x2 - x1
                center_x = x1 + box_width // 2
                
                # Physical distance calculations
                distance = (KNOWN_WIDTH_METERS * FOCAL_LENGTH) / max(box_width, 1)
                
                left_boundary = w_orig * 0.35
                right_boundary = w_orig * 0.65
                
                if center_x < left_boundary:
                    direction = "Left"
                elif center_x > right_boundary:
                    direction = "Right"
                else:
                    direction = "Center"
                    
                detection = {
                    "class": class_name,
                    "confidence": round(conf, 2),
                    "distance": round(distance, 2),
                    "direction": direction,
                    "bbox": [x1, y1, x2, y2]
                }
                current_detections.append(detection)
                
                if distance < closest_dist:
                    closest_dist = distance
                    closest_detection = detection
                    closest_direction = direction
                    
                # Visualize
                color = (0, 255, 0)
                if distance <= config["safety_distance"]:
                    color = (0, 0, 255)
                elif distance <= config["safety_distance"] * 2.0:
                    color = (0, 255, 255)
                    
                cv2.rectangle(processed_frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    processed_frame, 
                    f"{class_name} {distance:.1f}m", 
                    (x1, max(15, y1 - 8)), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    0.5, 
                    color, 
                    2
                )
                
            # Formulate Navigation Decisions
            if closest_detection and closest_dist <= config["safety_distance"] * 2.0:
                class_name = closest_detection["class"]
                
                if closest_dist <= config["safety_distance"]:
                    if closest_direction == "Center":
                        current_command = f"STOP! {class_name} Ahead"
                    elif closest_direction == "Left":
                        current_command = "MOVE RIGHT"
                    else:
                        current_command = "MOVE LEFT"
                else:
                    current_command = f"Caution: {class_name} {closest_direction}"
                
                # Event history logger
                should_log = True
                if len(detection_logs) > 0:
                    last_log = detection_logs[0]
                    if last_log["command"] == current_command:
                        should_log = False
                
                if should_log:
                    add_log_event(class_name, closest_dist, closest_direction, current_command)

        # Telemetry calculations
        latency = (time.time() - start_inference) * 1000
        
        # Render indicators on top of processed frame
        cv2.putText(
            processed_frame, 
            f"Latency: {latency:.1f}ms | AI: {'ON' if config['enable_ai'] else 'OFF'}", 
            (15, 30), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            0.6, 
            (255, 255, 255), 
            2
        )
        
        # Command bar indicator
        overlay_color = (0, 255, 0)
        if "STOP" in current_command:
            overlay_color = (0, 0, 255)
        elif "MOVE" in current_command or "Caution" in current_command:
            overlay_color = (0, 255, 255)
            
        cv2.rectangle(processed_frame, (10, h_orig - 45), (w_orig - 10, h_orig - 10), (0, 0, 0), -1)
        cv2.putText(
            processed_frame, 
            f"CMD: {current_command}", 
            (20, h_orig - 20), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            0.6, 
            overlay_color, 
            2
        )

        with frame_lock:
            latest_processed_frame = processed_frame.copy()
            
        with telemetry_lock:
            telemetry_data["latency_ms"] = round(latency, 1)
            telemetry_data["current_command"] = current_command
            telemetry_data["detections"] = current_detections

# Initialize processor
video_processor = VideoProcessor()
video_processor.start()

# Flask Router Endpoints

@app.route("/")
def index():
    return render_template("index.html")

def gen_frames():
    global latest_processed_frame
    while True:
        with frame_lock:
            if latest_processed_frame is None:
                # Placeholder dark frame
                placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(
                    placeholder, 
                    "Connecting to ESP32 Camera...", 
                    (120, 240), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    0.7, 
                    (255, 255, 255), 
                    2
                )
                ret, buffer = cv2.imencode('.jpg', placeholder)
                frame_bytes = buffer.tobytes()
            else:
                ret, buffer = cv2.imencode('.jpg', latest_processed_frame)
                frame_bytes = buffer.tobytes()
                
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n'
               b'Content-Length: ' + str(len(frame_bytes)).encode() + b'\r\n\r\n' + 
               frame_bytes + b'\r\n')
        time.sleep(0.04)

@app.route("/video_feed")
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route("/api/telemetry", methods=["GET"])
def get_telemetry():
    with telemetry_lock:
        return jsonify(telemetry_data)

@app.route("/api/settings", methods=["GET", "POST"])
def manage_settings():
    global config
    if request.method == "POST":
        data = request.json
        if not data:
            return jsonify({"status": "error", "message": "No input data"}), 400
            
        if "stream_url" in data:
            config["stream_url"] = str(data["stream_url"])
        if "conf_threshold" in data:
            config["conf_threshold"] = max(0.1, min(1.0, float(data["conf_threshold"])))
        if "enable_ai" in data:
            config["enable_ai"] = bool(data["enable_ai"])
        if "safety_distance" in data:
            config["safety_distance"] = max(0.5, min(5.0, float(data["safety_distance"])))
            
        save_config()
        return jsonify({"status": "success", "settings": config})
    else:
        return jsonify(config)

@app.route("/api/snapshot")
def get_snapshot():
    with frame_lock:
        if latest_frame is not None:
            snapshot_path = "snapshot.jpg"
            cv2.imwrite(snapshot_path, latest_frame)
            return send_file(snapshot_path, mimetype="image/jpeg", as_attachment=True, download_name="esp32_snapshot.jpg")
    return jsonify({"status": "error", "message": "No frame available"}), 404

if __name__ == "__main__":
    os.makedirs("templates", exist_ok=True)
    os.makedirs("static", exist_ok=True)
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
