import socket
import struct
import cv2
import numpy as np

HOST = "192.168.137.194"   # ESP32 IP
PORT = 5000

sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
sock.connect((HOST, PORT))

buffer = b""

while True:

    while len(buffer) < 4:
        buffer += sock.recv(1024)

    frame_size = struct.unpack("<I", buffer[:4])[0]
    buffer = buffer[4:]

    while len(buffer) < frame_size:
        buffer += sock.recv(1024)

    jpg = buffer[:frame_size]
    buffer = buffer[frame_size:]

    frame = cv2.imdecode(
        np.frombuffer(jpg, dtype=np.uint8),
        cv2.IMREAD_COLOR
    )

    if frame is not None:
        cv2.imshow("ESP32 TCP Stream", frame)

    if cv2.waitKey(1) == 27:
        break

sock.close()
cv2.destroyAllWindows()