import cv2
import math
import pyttsx3
import threading
import queue
from ultralytics import YOLO

# --- CONFIGURATION ---
# Your model path
model = YOLO('C:\\Users\\Asus\\Desktop\\ObjectDetection\\runs\\detect\\train\\weights\\best.pt') 

# INPUT VIDEO PATH (REPLACE THIS WITH YOUR VIDEO FILE PATH)
# Use r"..." to avoid path errors, or use double backslashes \\
VIDEO_PATH = r"C:\\Users\\Asus\\Downloads\\2053100-uhd_3840_2160_30fps.mp4" 

KNOWN_WIDTH_METERS = 0.5 
FOCAL_LENGTH = 600 

# Audio Setup
engine = pyttsx3.init()
engine.setProperty('rate', 150) 
speech_queue = queue.Queue()

def speaker_thread():
    while True:
        text = speech_queue.get()
        if text is None: break
        engine.say(text)
        engine.runAndWait()

t = threading.Thread(target=speaker_thread, daemon=True)
t.start()

def get_distance(pixel_width):
    if pixel_width == 0: return 999
    return (KNOWN_WIDTH_METERS * FOCAL_LENGTH) / pixel_width

def get_direction_suggestion(center_x, frame_width):
    center_threshold = frame_width // 3
    left_region = center_threshold
    right_region = frame_width - center_threshold

    if center_x < left_region:
        return "Move Right"
    elif center_x > right_region:
        return "Move Left"
    else:
        return "Stop or Caution"

# --- CHANGED: LOAD VIDEO INSTEAD OF CAMERA ---
cap = cv2.VideoCapture(VIDEO_PATH)

# Check if video opened successfully
if not cap.isOpened():
    print(f"Error: Could not open video file at {VIDEO_PATH}")
    print("Make sure the path is correct and the file exists.")
    exit()

print(f"Processing video: {VIDEO_PATH}...")

while True:
    success, img = cap.read()
    
    # If video finishes, break the loop
    if not success: 
        print("Video finished.")
        break

    # Run YOLO inference
    results = model(img, stream=True, verbose=False)
    
    frame_height, frame_width, _ = img.shape
    
    # Process detections
    for r in results:
        boxes = r.boxes
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            
            w = x2 - x1
            h = y2 - y1
            
            dist = get_distance(w)
            center_x = x1 + (w // 2)
            
            cls = int(box.cls[0])
            class_name = model.names[cls]
            
            conf = math.ceil((box.conf[0] * 100)) / 100
            
            # Logic Trigger
            if conf > 0.5 and dist < 3.0:
                suggestion = get_direction_suggestion(center_x, frame_width)
                
                # Visuals
                color = (0, 0, 255) 
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
                cv2.putText(img, f"{class_name} {dist:.1f}m", (x1, y1 - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                cv2.putText(img, suggestion, (x1, y2 + 20), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

                # Audio
                if speech_queue.empty():
                    msg = f"{class_name} approaching. {dist:.1f} meters. {suggestion}"
                    speech_queue.put(msg)
                    print(f"Speaking: {msg}")

    cv2.imshow('Navigation Assistant - Video Test', img)
    
    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()