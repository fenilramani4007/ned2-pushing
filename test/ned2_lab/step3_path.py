"""STEP 3 - teach the line by walking the puck along it.

The arm stays up at the viewing pose. Start at the START of the line:
  put the puck ON the line, take your hand away   -> SPACE (point saved)
  slide the puck about 3 cm further along the line -> SPACE ... until the GOAL
At the crossing just keep following the line - the order of your points is the path.
  x        undo last point
  f        finish and save (needs >= 5 points)
  q / Esc  quit without saving
"""
import os

import cv2
import numpy as np

import config as C
import lab
from path_utils import PushPath


def main():
    mapping = lab.Mapping.load()
    robot = lab.Robot()
    cam = lab.Camera()
    print(__doc__)
    robot.to_view()
    pts = []
    try:
        while True:
            view = cam.frame()
            px, _ = lab.find_puck(view)
            if px is not None:
                cv2.circle(view, tuple(px.astype(int)), 12, (0, 0, 255), 2)
            paper = lab.paper_mapping(mapping)          # line points lie on the paper
            for i, p in enumerate(pts):
                q = tuple(paper.to_pixel(p))
                cv2.circle(view, q, 4, (0, 255, 0), -1)
                if i:
                    cv2.line(view, tuple(paper.to_pixel(pts[i - 1])), q, (0, 255, 0), 1)
            if len(pts) >= 3:
                lab.draw_path(view, mapping, PushPath.from_waypoints(pts), (0, 200, 255))
            lab.put_lines(view, [
                "puck ON the line, hand away -> SPACE; slide ~3 cm along -> SPACE ...",
                f"points: {len(pts)}   x undo | f finish | q quit",
                "puck found" if px is not None else "puck NOT found"])
            cv2.imshow("STEP 3 - walk the puck along the line", view)
            k = lab.key()
            if k in (ord("q"), lab.KEY_ESC):
                print("quit - nothing saved"); break
            elif k == ord(" "):
                px, _ = lab.find_puck(cam.fresh(0.2))
                if px is None:
                    print("puck not found - nothing added")
                else:
                    pts.append(mapping.to_robot(px)); print(f"point {len(pts)} added")
            elif k == ord("x") and pts:
                pts.pop()
            elif k == ord("f"):
                if len(pts) < 5:
                    print("need at least 5 points"); continue
                path = PushPath.from_waypoints(pts)
                name = input("Name of this pattern (e.g. p1_straight, p4_wave): ").strip() or "unnamed"
                path.save(C.PATH_FILE, waypoints=np.array(pts))
                os.makedirs(f"{C.DATA}/paths", exist_ok=True)
                path.save(f"{C.DATA}/paths/{name}.npz", waypoints=np.array(pts))   # keep a copy of every pattern
                lab.save_setup(path_name=name)
                snap = cam.fresh(0.2)                          # photo of the sheet NOW, with the line drawn on it
                lab.draw_path(snap, mapping, path)
                cv2.imwrite(f"{C.DATA}/paths/{name}.jpg", snap)
                print(f"check photo -> {C.DATA}/paths/{name}.jpg (the green line must lie on the black line)")
                lo, hi = path.pts.min(0) - C.SAFETY_MARGIN, path.pts.max(0) + C.SAFETY_MARGIN
                lab.save_setup(bounds=[float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1])])
                print(f"SAVED {C.PATH_FILE}: line length {path.length*100:.1f} cm. Next: step4_track.py")
                break
    finally:
        cam.release(); cv2.destroyAllWindows(); robot.close()


if __name__ == "__main__":
    main()
