import cv2
import numpy as np
import requests
import queue
import threading
import torch
import pyttsx3
import time
from ultralytics import YOLO

# Configuration
ESP32_URL = "http://192.168.4.1/stream"  # Adjust if the IP is different
YOLO_MODEL = "yolov8n.pt"  # Make sure this is downloaded
MIDAS_MODEL_TYPE = "MiDaS_small"
TARGET_FPS = 30

class CameraReceiver:
    """Reads MJPEG stream from ESP32-CAM via HTTP and maintains a zero-lag buffer."""
    def __init__(self, url):
        self.url = url
        self.frame_queue = queue.Queue(maxsize=1)
        self.running = True

    def start(self):
        threading.Thread(target=self._receive_loop, daemon=True).start()

    def _receive_loop(self):
        bytes_data = b''
        while self.running:
            try:
                # Use a longer timeout (30s) to give the ESP32-CAM plenty of time to initialize or recover
                stream = requests.get(self.url, stream=True, timeout=30)
                for chunk in stream.iter_content(chunk_size=4096):
                    if not self.running:
                        break
                    bytes_data += chunk
                    a = bytes_data.find(b'\xff\xd8') # JPEG start
                    b = bytes_data.find(b'\xff\xd9') # JPEG end
                    
                    if a != -1 and b != -1:
                        jpg = bytes_data[a:b+2]
                        bytes_data = bytes_data[b+2:]
                        
                        frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                        if frame is not None:
                            # Drop old frame to keep zero-lag (always process freshest frame)
                            if self.frame_queue.full():
                                try:
                                    self.frame_queue.get_nowait()
                                except queue.Empty:
                                    pass
                            self.frame_queue.put(frame)
            except Exception as e:
                print(f"Stream error: {e}. Reconnecting in 2s...")
                time.sleep(2)

    def get_latest_frame(self):
        try:
            return self.frame_queue.get(timeout=1)
        except queue.Empty:
            return None

class VoiceEngine:
    """Handles text-to-speech asynchronously to prevent blocking the vision loop."""
    def __init__(self):
        self.engine = pyttsx3.init()
        self.engine.setProperty('rate', 180) # Speed up speech a bit
        self.queue = queue.Queue()
        self.running = True
        self.last_spoken_time = time.time()
        self.current_message = ""
        threading.Thread(target=self._speak_loop, daemon=True).start()

    def _speak_loop(self):
        while self.running:
            try:
                msg = self.queue.get(timeout=0.5)
                self.engine.say(msg)
                self.engine.runAndWait()
            except queue.Empty:
                pass

    def speak(self, text, cooldown=2.0):
        now = time.time()
        # Only speak if it's a new message, or the cooldown has passed
        if text != self.current_message or (now - self.last_spoken_time > cooldown):
            # Clear pending obsolete messages
            with self.queue.mutex:
                self.queue.queue.clear()
            self.queue.put(text)
            self.current_message = text
            self.last_spoken_time = now

class AIEngine:
    """Runs YOLO and MiDaS, fuses results, and computes navigation decisions."""
    def __init__(self):
        print("Initializing AI Models...")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # Load YOLO
        self.yolo = YOLO(YOLO_MODEL)
        self.yolo.to(self.device)
        
        # Try to load MiDaS (Requires internet on first run to download to cache)
        self.use_midas = False
        try:
            self.midas = torch.hub.load("intel-isl/MiDaS", MIDAS_MODEL_TYPE)
            self.midas.to(self.device)
            self.midas.eval()
            
            midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
            self.transform = midas_transforms.small_transform
            self.use_midas = True
            print("MiDaS Depth Model loaded successfully.")
        except Exception as e:
            print("=====================================================")
            print("WARNING: MiDaS could not be loaded (No Internet & Not in Cache).")
            print("Since you are connected to the ESP32 WiFi, you don't have internet.")
            print("Falling back to YOLO-only bounding-box distance estimation.")
            print("To use MiDaS: Connect to normal WiFi, run this script once, then connect back to ESP32.")
            print("=====================================================")

        # Danger thresholds for MiDaS (Note: Relative values! You may need to tune these based on testing)
        self.DANGER_THRESHOLD_IMMEDIATE = 1000  # High relative depth means CLOSE
        self.DANGER_THRESHOLD_NEAR = 600

    def process_frame(self, frame, voice_engine):
        start_time = time.time()
        
        if self.use_midas:
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # 1. Run MiDaS Depth Estimation
            input_batch = self.transform(img_rgb).to(self.device)
            with torch.no_grad():
                prediction = self.midas(input_batch)
                prediction = torch.nn.functional.interpolate(
                    prediction.unsqueeze(1),
                    size=img_rgb.shape[:2],
                    mode="bicubic",
                    align_corners=False,
                ).squeeze()
                depth_map = prediction.cpu().numpy()

        # 2. Run YOLOv8
        results = self.yolo(frame, verbose=False)
        obstacles = []
        
        # We only care about potential obstacles (person, car, bicycle, chair, etc.)
        # YOLOv8 COCO classes mapping (e.g., 0:person, 1:bicycle, 2:car, ..., 56:chair)
        
        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            
            # 3. Fuse Depth or Fallback
            w = x2 - x1
            h = y2 - y1
            
            if self.use_midas:
                # Calculate average depth in the central region of the bounding box
                cx1 = max(0, x1 + w // 4)
                cx2 = min(depth_map.shape[1], x2 - w // 4)
                cy1 = max(0, y1 + h // 4)
                cy2 = min(depth_map.shape[0], y2 - h // 4)
                
                if cx2 > cx1 and cy2 > cy1:
                    depth_crop = depth_map[cy1:cy2, cx1:cx2]
                    median_depth = np.median(depth_crop)
                else:
                    median_depth = depth_map[min(y1+h//2, depth_map.shape[0]-1), min(x1+w//2, depth_map.shape[1]-1)]
            else:
                # Fallback pseudo-depth based on bounding box height (taller box usually = closer)
                # Calibrated roughly to align with MiDaS danger thresholds
                median_depth = h * 3.5

            center_x = x1 + w // 2
            
            obstacles.append({
                "bbox": (x1, y1, x2, y2),
                "center_x": center_x,
                "depth": median_depth,
                "conf": conf
            })
            
            # Visualization
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"D:{median_depth:.1f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # 4. Navigation Decision Algorithm
        self._compute_navigation(frame, obstacles, frame.shape[1], voice_engine)

        if self.use_midas:
            # Draw depth heatmap for visualization
            depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_map, alpha=0.03), cv2.COLORMAP_JET)
            combined = cv2.hconcat([frame, depth_colormap])
        else:
            combined = frame
            cv2.putText(combined, "MiDaS Offline - Using YOLO BBox Size", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
        
        # Calculate latency
        latency = (time.time() - start_time) * 1000
        cv2.putText(combined, f"Latency: {latency:.1f}ms", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        cv2.imshow("ESP32-CAM Blind Navigation (Left: YOLO Fusion | Right: MiDaS)", combined)

    def _compute_navigation(self, frame, obstacles, width, voice_engine):
        if not obstacles:
            return

        # Sort obstacles so highest relative depth (closest to camera) is first
        obstacles.sort(key=lambda x: x["depth"], reverse=True)
        closest = obstacles[0]
        
        # Zones
        LEFT_ZONE = width * 0.33
        RIGHT_ZONE = width * 0.66
        
        position = "Center"
        if closest["center_x"] < LEFT_ZONE:
            position = "Left"
        elif closest["center_x"] > RIGHT_ZONE:
            position = "Right"

        depth_val = closest["depth"]
        
        # Prioritize immediate threats
        if depth_val > self.DANGER_THRESHOLD_IMMEDIATE:
            if position == "Center":
                voice_engine.speak("Stop! Obstacle Ahead", cooldown=1.0)
                cv2.putText(frame, "CMD: STOP!", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            elif position == "Left":
                voice_engine.speak("Move Right", cooldown=2.0)
                cv2.putText(frame, "CMD: MOVE RIGHT", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            elif position == "Right":
                voice_engine.speak("Move Left", cooldown=2.0)
                cv2.putText(frame, "CMD: MOVE LEFT", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        elif depth_val > self.DANGER_THRESHOLD_NEAR:
            if position == "Center":
                voice_engine.speak("Obstacle ahead. Move aside.", cooldown=3.0)
            
def main():
    print("Starting system...")
    voice = VoiceEngine()
    voice.speak("System initializing.")
    
    receiver = CameraReceiver(ESP32_URL)
    receiver.start()
    
    ai = AIEngine()
    
    print("Waiting for camera stream...")
    voice.speak("Waiting for camera.")
    
    while True:
        frame = receiver.get_latest_frame()
        if frame is not None:
            ai.process_frame(frame, voice)
            
        if cv2.waitKey(1) == 27: # ESC to quit
            break
            
    receiver.running = False
    voice.running = False
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
