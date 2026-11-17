"""STEP 4 - check tracking: is the puck found, and does the green line lie on the black line?

The arm goes to the viewing pose and shows the live camera.
  t        colour sliders on/off (adjust until ONLY the puck top is white in the mask)
           red object: keep H low > H high (e.g. 170 and 10) so the hue wraps around 0
  s        save the colour range -> data/setup.json
  q / Esc  quit
Move the puck around by hand: the red circle must follow it everywhere on the sheet,
and the numbers (robot x, y) should change smoothly.
"""
import cv2
import numpy as np

import lab
from path_utils import PushPath

import config as C

NAMES = ["H low", "S low", "V low", "H high", "S high", "V high"]


def main():
    mapping = lab.Mapping.load()
    path, _ = PushPath.load(C.PATH_FILE)
    robot = lab.Robot()
    cam = lab.Camera()
    print(__doc__)
    robot.to_view()
    lo, hi = lab.hsv_range()
    tuning = False
    try:
        while True:
            view = cam.frame()
            if tuning:
                vals = [cv2.getTrackbarPos(n, "colour") for n in NAMES]
                lo, hi = np.array(vals[:3]), np.array(vals[3:])
            px, mask = lab.find_puck(view, lo, hi) if tuning else lab.find_puck(view)
            lab.draw_path(view, mapping, path)
            lines = ["green = line, red = puck | t sliders | s save colour | q quit"]
            if px is not None:
                cv2.circle(view, tuple(px.astype(int)), 12, (0, 0, 255), 2)
                xy = mapping.to_robot(px)
                s, dist = path.project(xy)
                lines.append(f"puck x {xy[0]*1000:.0f} y {xy[1]*1000:.0f} mm | "
                             f"{dist*1000:.0f} mm from line | progress {s/path.length:.0%}")
            else:
                lines.append("puck NOT found - press t and tune")
            cv2.imshow("STEP 4 - tracking", lab.put_lines(view, lines))
            if tuning:
                cv2.imshow("colour", mask)
            k = lab.key()
            if k in (ord("q"), lab.KEY_ESC):
                break
            elif k == ord("t"):
                tuning = not tuning
                if tuning:
                    cv2.namedWindow("colour")
                    for n, v in zip(NAMES, list(lo) + list(hi)):
                        cv2.createTrackbar(n, "colour", int(v), 179 if n.startswith("H") else 255, lambda _: None)
                else:
                    cv2.destroyWindow("colour")
            elif k == ord("s"):
                lab.save_setup(hsv_low=[int(v) for v in lo], hsv_high=[int(v) for v in hi], detect_mode="colour")
                print("colour range saved")
    finally:
        cam.release(); cv2.destroyAllWindows(); robot.close()


if __name__ == "__main__":
    main()
