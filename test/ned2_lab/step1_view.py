"""STEP 1 - find and save the viewing pose (where the wrist camera sees the whole sheet).

Click the camera window first, then:
  m        Free Motion on/off  (HOLD THE ARM before switching it on)
  h        hold: robot keeps the arm exactly where it is now (no turning)
  c        straighten: tool points straight down (NOT needed for viewing)
  e / d    image brighter / darker      a  auto exposure on/off
  s        SAVE this pose + camera brightness  -> data/setup.json
  q / Esc  quit
Goal: the whole SHEET plus a strip of table around it is in the picture.
WRIST: lift the camera with the shoulder and elbow and keep the wrist (joint 5) fairly
straight - the screen shows its angle. A strongly bent wrist overloads joint 5
(hardware error 32): the robot then refuses every move until it is restarted.
The camera may look down at an angle; the calibration (step 2) handles that.
"""
import math
import time

import cv2

import config as C
import lab


WRIST_LIMIT = 30      # degrees; |joint 5| above this = heavy load on the small wrist motor


def main():
    robot = lab.Robot()
    cam = lab.Camera()
    print(__doc__)
    wrist, last_ask, lost = 0.0, 0.0, 0
    try:
        while True:
            img = cam.frame()
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            blown = (gray >= 250).mean() * 100
            ok_light = blown < 1.0 and 60 < gray.mean() < 200
            view = img.copy()
            h, w = view.shape[:2]
            cv2.drawMarker(view, (w // 2, h // 2), (255, 255, 0), cv2.MARKER_CROSS, 30, 1)
            if time.time() - last_ask > 0.5:                  # ask the robot twice a second, not every frame
                last_ask = time.time()
                try:
                    wrist = math.degrees(robot.joints()[4])
                    lost = 0
                except Exception:
                    lost += 1
                    if lost >= 3:
                        print("\nConnection to the robot LOST (Wi-Fi dropped or robot restarted). Stopping.\n"
                              "Run the script again once the robot is reachable.")
                        break
            wrist_ok = abs(wrist) <= WRIST_LIMIT
            lab.put_lines(view, [
                f"{'FREE MOTION - move the arm by hand' if robot.free else 'HOLDING'}",
                f"brightness {'auto' if cam.auto else cam.exposure}  "
                f"({'OK' if ok_light else 'too dark/bright: e / d'})",
                "m free motion | h hold | e/d light | s SAVE | q quit",
            ], (0, 255, 0) if ok_light else (0, 165, 255))
            lab.put_lines(view, ["", "", "", f"wrist (joint 5): {wrist:+.0f} deg  "
                                 + ("OK" if wrist_ok else f"TOO BENT (keep within +-{WRIST_LIMIT})")],
                          (0, 255, 0) if wrist_ok else (0, 0, 255))
            cv2.imshow("STEP 1 - viewing pose", view)
            k = lab.key()
            try:
                if k in (ord("q"), lab.KEY_ESC):
                    break
                elif k == ord("m"):
                    robot.free_motion(not robot.free)
                elif k == ord("c"):
                    robot.straighten()
                elif k == ord("h"):
                    robot.free_motion(False)         # hold exactly here, no turning
                elif k == ord("e") and not cam.auto:
                    cam.set_exposure(False, min(cam.exposure + 1, 0))
                elif k == ord("d") and not cam.auto:
                    cam.set_exposure(False, max(cam.exposure - 1, -13))
                elif k == ord("a"):
                    cam.set_exposure(not cam.auto, cam.exposure)
                elif k == ord("s"):
                    if robot.free:
                        robot.free_motion(False)     # hold exactly here (no straightening: keeps the wrist as you set it)
                    wrist = math.degrees(robot.joints()[4])
                    if abs(wrist) > WRIST_LIMIT:
                        print(f"NOT saved: wrist (joint 5) is bent {wrist:+.0f} deg. Straighten the wrist and lift the "
                              f"camera with the shoulder/elbow instead (within +-{WRIST_LIMIT} deg).")
                        continue
                    p = robot.pose()
                    lab.save_setup(view_joints=robot.joints(),
                                   view_pose=[p.x, p.y, p.z, p.roll, p.pitch, p.yaw],
                                   exposure=cam.exposure, auto_exposure=cam.auto)
                    cv2.imwrite(f"{C.DATA}/view.jpg", cam.fresh())
                    print("SAVED viewing pose -> data/setup.json, photo -> data/view.jpg")
                    print("Next: step2_calibrate.py")
            except lab.MoveFailed as e:
                print(f"Robot stopped ({e}). Collision cleared - try again.")

    finally:
        cam.release(); cv2.destroyAllWindows(); robot.close()


if __name__ == "__main__":
    main()
