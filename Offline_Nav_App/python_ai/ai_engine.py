import cv2
import numpy as np
import requests
import queue
import threading
import torch
import pyttsx3
import time
import base64
import json
import asyncio
import websockets
from ultralytics import YOLO
import sys

# Configure depending on if Vosk is available
try:
    from vosk import Model, KaldiRecognizer
    import pyaudio
    VOSK_AVAILABLE = True
except ImportError:
    VOSK_AVAILABLE = False
    print("Vosk or PyAudio not found. STT will be disabled.")

# Configuration
ESP32_URL = "http://192.168.4.1/stream"  
WS_URL = "ws://localhost:8081"
YOLO_MODEL = "../../yolov8n.pt" # Points to the parent Surdas directory
MIDAS_MODEL_TYPE = "MiDaS_small"

# --- Globals for async communication ---
ws_connection = None
tts_queue = queue.Queue()

class CameraReceiver:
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
                stream = requests.get(self.url, stream=True, timeout=30)
                for chunk in stream.iter_content(chunk_size=4096):
                    if not self.running: break
                    bytes_data += chunk
                    a = bytes_data.find(b'\xff\xd8')
                    b = bytes_data.find(b'\xff\xd9')
                    if a != -1 and b != -1:
                        jpg = bytes_data[a:b+2]
                        bytes_data = bytes_data[b+2:]
                        frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                        if frame is not None:
                            if self.frame_queue.full():
                                try: self.frame_queue.get_nowait()
                                except: pass
                            self.frame_queue.put(frame)
            except Exception as e:
                print(f"[Camera] Error: {e}. Reconnecting in 2s...")
                time.sleep(2)

    def get_latest_frame(self):
        try: return self.frame_queue.get(timeout=1)
        except queue.Empty: return None

class VoiceEngine:
    def __init__(self):
        self.engine = pyttsx3.init()
        self.engine.setProperty('rate', 180)
        self.running = True
        threading.Thread(target=self._speak_loop, daemon=True).start()

    def _speak_loop(self):
        while self.running:
            try:
                # Get text from global queue (populated by WebSocket or local)
                msg = tts_queue.get(timeout=0.5)
                self.engine.say(msg)
                self.engine.runAndWait()
            except queue.Empty:
                pass

class STTEngine:
    def __init__(self):
        if not VOSK_AVAILABLE: return
        self.running = True
        # Note: You MUST download the vosk model and extract to 'model' folder
        # For this prototype, we'll gracefully handle missing model
        try:
            self.model = Model("model")
            self.recognizer = KaldiRecognizer(self.model, 16000)
            self.p = pyaudio.PyAudio()
            self.stream = self.p.open(format=pyaudio.paInt16, channels=1, rate=16000, input=True, frames_per_buffer=8192)
            self.stream.start_stream()
            threading.Thread(target=self._listen_loop, daemon=True).start()
            print("Vosk STT started.")
        except Exception as e:
            print(f"Vosk Model not found locally or mic error: {e}")
            self.running = False

    def _listen_loop(self):
        while self.running:
            try:
                data = self.stream.read(4096, exception_on_overflow=False)
                if self.recognizer.AcceptWaveform(data):
                    result = json.loads(self.recognizer.Result())
                    text = result.get("text", "")
                    if text:
                        print(f"[STT User]: {text}")
                        # Send to Node.js backend
                        if ws_connection:
                            asyncio.run_coroutine_threadsafe(
                                ws_connection.send(json.dumps({"type": "stt", "text": text})),
                                ws_loop
                            )
            except Exception as e:
                pass

class AIEngine:
    def __init__(self):
        print("Initializing AI Models...")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.yolo = YOLO(YOLO_MODEL)
        self.yolo.to(self.device)
        self.use_midas = False
        try:
            self.midas = torch.hub.load("intel-isl/MiDaS", MIDAS_MODEL_TYPE, trust_repo=True)
            self.midas.to(self.device)
            self.midas.eval()
            midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
            self.transform = midas_transforms.small_transform
            self.use_midas = True
        except Exception as e:
            print(f"Running in YOLO-only offline mode (MiDaS not found or network offline). Error: {e}")

    def process_frame(self, frame):
        start_time = time.time()
        
        if self.use_midas:
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            input_batch = self.transform(img_rgb).to(self.device)
            with torch.no_grad():
                prediction = self.midas(input_batch)
                prediction = torch.nn.functional.interpolate(prediction.unsqueeze(1), size=img_rgb.shape[:2], mode="bicubic", align_corners=False).squeeze()
                depth_map = prediction.cpu().numpy()

        results = self.yolo(frame, verbose=False)
        obstacles = []
        
        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls_name = self.yolo.names[int(box.cls[0])]
            
            w = x2 - x1
            h = y2 - y1
            
            if self.use_midas:
                cx1 = max(0, x1 + w // 4)
                cx2 = min(depth_map.shape[1], x2 - w // 4)
                cy1 = max(0, y1 + h // 4)
                cy2 = min(depth_map.shape[0], y2 - h // 4)
                if cx2 > cx1 and cy2 > cy1:
                    median_depth = np.median(depth_map[cy1:cy2, cx1:cx2])
                else:
                    median_depth = depth_map[min(y1+h//2, depth_map.shape[0]-1), min(x1+w//2, depth_map.shape[1]-1)]
            else:
                median_depth = h * 3.5

            center_x = x1 + w // 2
            pos = "center"
            if center_x < frame.shape[1] * 0.33: pos = "left"
            elif center_x > frame.shape[1] * 0.66: pos = "right"

            obstacles.append({
                "bbox": [x1, y1, x2, y2],
                "center_x": center_x,
                "depth": float(median_depth),
                "conf": float(conf),
                "class_name": cls_name,
                "position": pos
            })

        obstacles.sort(key=lambda x: x["depth"], reverse=True)
        latency = (time.time() - start_time) * 1000
        fps = 1000 / latency if latency > 0 else 0

        # Encode frame to base64 for Electron UI
        _, buffer = cv2.imencode('.jpg', frame)
        jpg_as_text = base64.b64encode(buffer).decode('utf-8')

        return obstacles, jpg_as_text, latency, fps

# --- WebSocket Client ---
ws_loop = asyncio.new_event_loop()

async def ws_client(ai, receiver):
    global ws_connection
    while True:
        try:
            async with websockets.connect(WS_URL) as ws:
                ws_connection = ws
                print("Connected to Node.js WebSocket Server.")
                
                # Start listener task for incoming TTS
                async def listen():
                    async for msg in ws:
                        data = json.loads(msg)
                        if data.get('type') == 'tts':
                            tts_queue.put(data['text'])
                asyncio.create_task(listen())

                while True:
                    frame = receiver.get_latest_frame()
                    if frame is not None:
                        obstacles, frame_b64, lat, fps = ai.process_frame(frame)
                        
                        await ws.send(json.dumps({"type": "frame", "image": frame_b64}))
                        await ws.send(json.dumps({"type": "obstacles", "obstacles": obstacles}))
                        await ws.send(json.dumps({"type": "metrics", "latency": lat, "fps": fps}))
                        
                    await asyncio.sleep(0.01)
        except Exception as e:
            print(f"WS Error: {e}. Retrying in 2s...")
            await asyncio.sleep(2)

def main():
    voice = VoiceEngine()
    stt = STTEngine()
    receiver = CameraReceiver(ESP32_URL)
    receiver.start()
    ai = AIEngine()
    
    # Run async loop in main thread
    asyncio.set_event_loop(ws_loop)
    ws_loop.run_until_complete(ws_client(ai, receiver))

if __name__ == "__main__":
    main()
