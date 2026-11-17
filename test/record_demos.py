"""
record_demos.py - record imitation-learning demonstrations on the Niryo Ned2.

Each demo is saved as:
    data/<shape>_<timestamp>/
        frames/000000.jpg, 000001.jpg, ...
        poses.csv   (t, frame, x, y, z, roll, pitch, yaw)
        meta.json   (shape, settings, number of frames, error if any)

Controls (click inside the "Ned2 recorder" window first so it gets the keys):
    SPACE / s / Enter   start / stop a demo
    b                   mark the last saved demo as BAD (folder gets a _BAD suffix)
    q / Esc             quit

Install:  pip install pyniryo opencv-python
"""

import csv
import json
import os
import threading
import time
import traceback
from datetime import datetime

import cv2
from pyniryo import NiryoRobot

# ---------------- settings ----------------
ROBOT_IP = "10.10.10.10"       # robot hotspot address
CAMERA_INDEX = 1               # the index that showed the wrist view in find_camera.py
RATE_HZ = 10                   # samples per second
FRAME_SIZE = (640, 480)        # width, height requested from the camera
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
FREE_MOTION = True             # True = push by hand (hand-guiding)
KEY_WAIT_MS = 20               # longer than 1 ms so Windows does not miss key presses
# ------------------------------------------

START_STOP_KEYS = {ord(" "), ord("s"), 13}   # 13 = Enter
QUIT_KEYS = {ord("q"), 27}                    # 27 = Esc


class LatestFrame:
    """Reads the camera in a background thread and keeps only the newest frame,
    so every saved frame matches the moment the pose was read."""

    def __init__(self, index):
        self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_SIZE[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_SIZE[1])
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        # Try to lock focus/exposure (not every webcam supports this - harmless if ignored)
        self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError(f"Camera {index} gives no image - check CAMERA_INDEX")
        self.frame = frame
        self.lock = threading.Lock()
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()
            if ok:
                with self.lock:
                    self.frame = frame

    def get(self):
        with self.lock:
            return self.frame.copy()

    def close(self):
        self.running = False
        time.sleep(0.1)
        self.cap.release()


class Demo:
    """One recording: opens the folder + CSV, writes rows, and always finishes cleanly."""

    def __init__(self, shape):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.folder = os.path.join(DATA_DIR, f"{shape}_{stamp}")
        os.makedirs(os.path.join(self.folder, "frames"))
        self.shape = shape
        self.csv_file = open(os.path.join(self.folder, "poses.csv"), "w", newline="")
        self.writer = csv.writer(self.csv_file)
        self.writer.writerow(["t", "frame", "x", "y", "z", "roll", "pitch", "yaw"])
        self.csv_file.flush()
        self.n = 0
        self.t0 = time.time()

    def add(self, frame, p):
        name = f"{self.n:06d}.jpg"
        if not cv2.imwrite(os.path.join(self.folder, "frames", name), frame):
            raise RuntimeError(f"could not write image {name} (disk full or bad path?)")
        t = time.time() - self.t0
        self.writer.writerow([f"{t:.3f}", name,
                              f"{p.x:.5f}", f"{p.y:.5f}", f"{p.z:.5f}",
                              f"{p.roll:.5f}", f"{p.pitch:.5f}", f"{p.yaw:.5f}"])
        self.csv_file.flush()   # row is on disk even if the script dies later
        self.n += 1

    def finish(self, error=None):
        self.csv_file.close()
        meta = {"shape": self.shape, "frames": self.n, "rate_hz": RATE_HZ,
                "camera_index": CAMERA_INDEX, "frame_size": FRAME_SIZE,
                "free_motion": FREE_MOTION, "recorded": datetime.now().isoformat()}
        if error:
            meta["error"] = error
        with open(os.path.join(self.folder, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        print(f"Saved {self.n} frames ({self.n / RATE_HZ:.1f} s) in {self.folder}")
        if error:
            print(f"  (stopped because of an error: {error})")


def main():
    shape = input("Path shape for this session (e.g. figure8, s_bend, straight): ").strip() or "unknown"

    print("Connecting to robot...")
    robot = NiryoRobot(ROBOT_IP)
    robot.calibrate_auto()
    if FREE_MOTION:
        robot.set_learning_mode(True)
        print("Free Motion is ON - you can move the arm by hand.")

    # quick check that pose reading works before we start recording
    print("Pose check:", robot.get_pose())

    cam = LatestFrame(CAMERA_INDEX)
    period = 1.0 / RATE_HZ

    demo, last_saved = None, None
    print("Ready. Click the camera window, then:")
    print("  SPACE/s/Enter = start/stop demo,  b = mark last demo bad,  q/Esc = quit")

    try:
        while True:
            loop_start = time.time()
            frame = cam.get()

            if demo:
                try:
                    demo.add(frame, robot.get_pose())
                except Exception as e:
                    traceback.print_exc()
                    demo.finish(error=repr(e))
                    last_saved, demo = demo.folder, None

            # preview with status text
            view = frame.copy()
            status = f"REC  {shape}  frames: {demo.n}" if demo else f"ready  ({shape})"
            cv2.putText(view, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 0, 255) if demo else (0, 200, 0), 2)
            cv2.imshow("Ned2 recorder", view)
            key = cv2.waitKey(KEY_WAIT_MS) & 0xFF

            if key != 255:
                print(f"key pressed: {key!r} ({chr(key) if 32 <= key < 127 else 'special'})")

            if key in START_STOP_KEYS:
                if not demo:
                    demo = Demo(shape)
                    print(f"Recording -> {demo.folder}")
                else:
                    demo.finish()
                    last_saved, demo = demo.folder, None
            elif key == ord("b") and last_saved and not demo:
                os.rename(last_saved, last_saved + "_BAD")
                print(f"Marked as bad: {last_saved}_BAD")
                last_saved = None
            elif key in QUIT_KEYS:
                break

            # keep a steady rate
            time.sleep(max(0.0, period - (time.time() - loop_start)))
    finally:
        if demo:
            demo.finish(error="script ended while recording")
        cam.close()
        cv2.destroyAllWindows()
        robot.close_connection()
        print("Done.")


if __name__ == "__main__":
    main()
