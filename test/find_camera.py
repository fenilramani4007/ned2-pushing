# find_camera.py
import cv2

for i in range(5):
    cam = cv2.VideoCapture(i, cv2.CAP_DSHOW)   # DirectShow backend works best on Windows
    ok, frame = cam.read()
    if ok:
        cv2.imwrite(f"cam_{i}.jpg", frame)
        print(f"Index {i}: OK {frame.shape} -> saved cam_{i}.jpg")
    else:
        print(f"Index {i}: nothing")
    cam.release()