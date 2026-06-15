import cv2

cap = cv2.VideoCapture("tcp://raspberrypi.local:8554", cv2.CAP_FFMPEG)

while True:
    ret, frame = cap.read()
    if not ret:
        print("no frame")
        continue

    cv2.imshow("Pi Camera Stream", frame)
    if cv2.waitKey(1) == 27:
        break
