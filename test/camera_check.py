"""
camera_check.py - step 1 of PLAN.md: set the camera exposure and the pushing pose.

What you do:
  1. Run the script. The robot calibrates and switches to Free Motion.
  2. Hold the arm and move the tip to pushing height: just above the paper,
     tool pointing down, with the cap in front of the tip.
  3. Press c to straighten the tool so it points exactly down (the robot moves a little and holds).
  4. Press e / d until the image is not washed out (the "blown" value is low and the text turns green).
  5. Press p to save the pose and the camera settings to setup.json.
     Later scripts (teleop, recording) read setup.json.

Keys (click inside the camera window first):
  e / d   brighter / darker (exposure step)
  a       auto exposure on / off
  h       show over-exposed pixels in red
  m       toggle: robot holds still  <->  Free Motion (HOLD THE ARM before switching to Free Motion)
  c       straighten the tool to point straight down (the robot moves a little)
  p       save pose + camera settings to setup.json and save a snapshot
  q / Esc quit

Install:  pip install pyniryo opencv-python numpy
"""

import json
import os
import time
from datetime import datetime

import cv2
import numpy as np
from pyniryo import NiryoRobot

# ---------------- settings ----------------
ROBOT_IP = "10.10.10.10"
CAMERA_INDEX = 0
FRAME_SIZE = (640, 480)
START_EXPOSURE = -6          # DirectShow exposure is a log2 scale: -13 = very dark, 0 = very bright
POINT_DOWN_PITCH = 1.57      # Ned2: roll 0, pitch 1.57 = tool points straight down
HERE = os.path.dirname(os.path.abspath(__file__))
SETUP_FILE = os.path.join(HERE, "setup.json")
SNAP_DIR = os.path.join(HERE, "checks")
# ------------------------------------------


def open_camera():
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_SIZE[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_SIZE[1])
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    ok, _ = cap.read()
    if not ok:
        raise RuntimeError(f"Camera {CAMERA_INDEX} gives no image - check CAMERA_INDEX")
    return cap


def set_exposure(cap, auto, exposure):
    # DirectShow: 0.75 = auto exposure, 0.25 = manual
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75 if auto else 0.25)
    if not auto:
        cap.set(cv2.CAP_PROP_EXPOSURE, exposure)


def image_stats(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mean = float(gray.mean())
    blown = float((gray >= 250).mean() * 100)   # % of pixels that are pure white
    return mean, blown, gray


def pose_text(p):
    return (f"x {p.x*1000:6.1f}  y {p.y*1000:6.1f}  z {p.z*1000:6.1f} mm   "
            f"roll {p.roll:5.2f}  pitch {p.pitch:5.2f}  yaw {p.yaw:5.2f}")


def main():
    print("Connecting to robot...")
    robot = NiryoRobot(ROBOT_IP)
    robot.calibrate_auto()
    robot.set_learning_mode(True)
    free_motion = True
    print("Free Motion ON - hold the arm and move the tip to pushing height.")

    cap = open_camera()
    auto, exposure = False, START_EXPOSURE
    set_exposure(cap, auto, exposure)
    highlight = False

    pose, last_pose_read = None, 0.0
    doc = __doc__ or ""
    if "Keys" in doc:
        print(doc.split("Keys", 1)[1])

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("camera read failed")
                time.sleep(0.1)
                continue

            # read the pose twice per second (enough for display, keeps the view smooth)
            if time.time() - last_pose_read > 0.5:
                try:
                    pose = robot.get_pose()
                except Exception as e:
                    print("get_pose failed:", repr(e))
                last_pose_read = time.time()

            mean, blown, gray = image_stats(frame)
            view = frame.copy()
            if highlight:
                view[gray >= 250] = (0, 0, 255)

            # crosshair at the image centre
            h, w = view.shape[:2]
            cv2.line(view, (w // 2 - 15, h // 2), (w // 2 + 15, h // 2), (255, 255, 0), 1)
            cv2.line(view, (w // 2, h // 2 - 15), (w // 2, h // 2 + 15), (255, 255, 0), 1)

            good = blown < 1.0 and 60 < mean < 200
            exp_text = "auto" if auto else f"{exposure}"
            lines = [
                (f"exposure {exp_text}   mean {mean:5.1f}   blown {blown:4.1f}%",
                 (0, 200, 0) if good else (0, 0, 255)),
                ("FREE MOTION" if free_motion else "HOLDING", (0, 200, 255)),
            ]
            if pose:
                tilt_ok = abs(pose.roll) < 0.1 and abs(pose.pitch - POINT_DOWN_PITCH) < 0.1
                lines.append((pose_text(pose), (0, 200, 0) if tilt_ok else (0, 165, 255)))
            for i, (txt, col) in enumerate(lines):
                cv2.putText(view, txt, (10, 25 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)

            cv2.imshow("camera check", view)
            key = cv2.waitKey(20) & 0xFF

            if key in (ord("q"), 27):
                break
            elif key == ord("e") and not auto:
                exposure = min(exposure + 1, 0)
                set_exposure(cap, auto, exposure)
                print("exposure", exposure)
            elif key == ord("d") and not auto:
                exposure = max(exposure - 1, -13)
                set_exposure(cap, auto, exposure)
                print("exposure", exposure)
            elif key == ord("a"):
                auto = not auto
                set_exposure(cap, auto, exposure)
                print("auto exposure", "ON" if auto else "OFF")
            elif key == ord("h"):
                highlight = not highlight
            elif key == ord("m"):
                free_motion = not free_motion
                robot.set_learning_mode(free_motion)
                print("Free Motion ON" if free_motion else "Robot holds still")
            elif key == ord("c"):
                try:
                    p = robot.get_pose()
                    robot.set_learning_mode(False)
                    free_motion = False
                    print("Straightening tool...")
                    robot.move_pose(p.x, p.y, p.z, 0.0, POINT_DOWN_PITCH, p.yaw)
                    pose = robot.get_pose()
                    print("Now:", pose_text(pose))
                except Exception as e:
                    print("straighten failed:", repr(e))
            elif key == ord("p"):
                try:
                    p = robot.get_pose()
                except Exception as e:
                    print("could not read pose, nothing saved:", repr(e))
                    continue
                setup = {
                    "camera_index": CAMERA_INDEX,
                    "frame_size": FRAME_SIZE,
                    "auto_exposure": auto,
                    "exposure": exposure,
                    "push_pose": {"x": p.x, "y": p.y, "z": p.z,
                                  "roll": p.roll, "pitch": p.pitch, "yaw": p.yaw},
                    "image_mean": round(mean, 1),
                    "image_blown_percent": round(blown, 2),
                    "saved": datetime.now().isoformat(timespec="seconds"),
                }
                with open(SETUP_FILE, "w") as f:
                    json.dump(setup, f, indent=2)
                os.makedirs(SNAP_DIR, exist_ok=True)
                snap = os.path.join(SNAP_DIR, f"snap_{datetime.now():%Y%m%d_%H%M%S}.jpg")
                cv2.imwrite(snap, frame)
                print(f"Saved {SETUP_FILE}")
                print(f"  pose: {pose_text(p)}")
                print(f"  snapshot: {snap}")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        robot.close_connection()
        print("Done.")


if __name__ == "__main__":
    main()
