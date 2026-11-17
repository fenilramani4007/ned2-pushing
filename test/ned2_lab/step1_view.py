"""STEP 1 - find and save the viewing pose (where the wrist camera sees the whole sheet).

Click the camera window first, then:
  m        Free Motion on/off  (HOLD THE ARM before switching it on)
  c        straighten: tool points straight down, robot holds still
  e / d    image brighter / darker      a  auto exposure on/off
  s        SAVE this pose + camera brightness  -> data/setup.json
  q / Esc  quit
Goal: the whole line (start and goal) and some paper around it are in the picture.
"""
import cv2

import config as C
import lab


def main():
    robot = lab.Robot()
    cam = lab.Camera()
    print(__doc__)
    try:
        while True:
            img = cam.frame()
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            blown = (gray >= 250).mean() * 100
            ok_light = blown < 1.0 and 60 < gray.mean() < 200
            view = img.copy()
            h, w = view.shape[:2]
            cv2.drawMarker(view, (w // 2, h // 2), (255, 255, 0), cv2.MARKER_CROSS, 30, 1)
            lab.put_lines(view, [
                f"{'FREE MOTION - move the arm by hand' if robot.free else 'HOLDING'}",
                f"brightness {'auto' if cam.auto else cam.exposure}  "
                f"({'OK' if ok_light else 'too dark/bright: e / d'})",
                "m free motion | c straighten | e/d light | s SAVE | q quit",
            ], (0, 255, 0) if ok_light else (0, 165, 255))
            cv2.imshow("STEP 1 - viewing pose", view)
            k = lab.key()
            try:
                if k in (ord("q"), lab.KEY_ESC):
                    break
                elif k == ord("m"):
                    robot.free_motion(not robot.free)
                elif k == ord("c"):
                    robot.straighten()
                elif k == ord("e") and not cam.auto:
                    cam.set_exposure(False, min(cam.exposure + 1, 0))
                elif k == ord("d") and not cam.auto:
                    cam.set_exposure(False, max(cam.exposure - 1, -13))
                elif k == ord("a"):
                    cam.set_exposure(not cam.auto, cam.exposure)
                elif k == ord("s"):
                    if robot.free:
                        robot.straighten()           # never save a sagging free-motion pose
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
