"""STEP 2 - calibrate: link camera pixels to robot (x, y), and measure the table height.

The object itself is the calibration marker (run object_setup.py first so it is found).
Repeat 8-10 times, object at different places spread over the whole sheet (corners + middle).
TWO HEIGHTS: do about half the points with the object standing on the paper and the other
half with the object standing on a small box / book 3-5 cm high (not the object's colour).
Then the calibration works for objects of ANY height - a new object needs no new calibration.

  A) Arm is up at the viewing pose. Put the puck somewhere new.  -> SPACE (photo)
  B) m   Free Motion (hold the arm), bring the tip just ABOVE the centre of the puck's top
     c   straighten: the arm lifts 1.5 cm, points down and holds (never straighten while touching!)
     i/k j/l   nudge 2 mm  forward/back, left/right
     o   lower 2 mm at a time until the tip just touches the top   (u = up)
     SPACE   record this point -> arm goes back up to the viewing pose

Once (any time): tip above the PAPER -> c -> o until it just touches -> z  (table height)
  x        undo last point
  f        finish and save (needs >= 6 points and the table height)
  q / Esc  quit without saving
"""
import cv2
import numpy as np

import config as C
import lab


def go_view(robot):
    p = robot.pose()
    robot.free_motion(False)
    try:
        robot.raise_to(p.z + 0.05)          # lift 5 cm first (same tool angle), never sweep over the puck
    except lab.MoveFailed as e:
        print(f"(lift skipped: {e})")
    robot.to_view()


def main():
    lab.need(lab.load_setup(), "view_joints", "step1_view.py")
    robot = lab.Robot()
    cam = lab.Camera()
    print(__doc__)
    try:
        go_view(robot)
    except lab.MoveFailed as e:
        print(f"Could not reach the viewing pose ({e}). Collision cleared - run the script again.")
        cam.release(); robot.close()
        return
    pix, xyz, table_z = [], [], lab.load_setup().get("table_z")
    state, photo, puck_px = "A", None, None
    nudges = {ord("i"): (C.NUDGE, 0, 0), ord("k"): (-C.NUDGE, 0, 0), ord("j"): (0, C.NUDGE, 0),
              ord("l"): (0, -C.NUDGE, 0), ord("u"): (0, 0, C.NUDGE), ord("o"): (0, 0, -C.NUDGE)}
    try:
        while True:
            if state == "A":
                view = cam.frame()
                puck_px, _ = lab.find_puck(view)
                if puck_px is not None:
                    cv2.circle(view, tuple(puck_px.astype(int)), 12, (0, 0, 255), 2)
                msg = ["A) put the puck somewhere NEW, then SPACE",
                       "puck found" if puck_px is not None else "puck NOT found - see step4 colour tuning"]
            else:
                view = photo.copy()
                cv2.circle(view, tuple(puck_px.astype(int)), 12, (0, 0, 255), 2)
                p = robot.pose()
                msg = ["B) m free motion -> tip on puck CENTRE -> c straighten",
                       "   i/k j/l nudge, u/o up/down, then SPACE to record",
                       f"tip x {p.x*1000:.1f} y {p.y*1000:.1f} z {p.z*1000:.1f} mm  pitch {p.pitch:.2f}"
                       f"  {'FREE MOTION' if robot.free else 'HOLDING'}"]
            for q in pix:
                cv2.drawMarker(view, (int(q[0]), int(q[1])), (0, 255, 0), cv2.MARKER_CROSS, 14, 2)
            hs = sorted({round((q[2] - (table_z or 0)) * 100) for q in xyz}) if table_z is not None else []
            msg.append(f"points: {len(pix)}/8+  heights (cm): {hs}  table: "
                       f"{'%.1f mm' % (table_z * 1000) if table_z is not None else 'NOT SET (z)'}"
                       "   x undo | f finish | q quit")
            cv2.imshow("STEP 2 - calibrate", lab.put_lines(view, msg))
            k = lab.key()
            try:

                if k in (ord("q"), lab.KEY_ESC):
                    print("quit - nothing saved"); break
                elif k == ord("m"):
                    robot.free_motion(not robot.free)
                elif k == ord("c"):
                    robot.straighten()
                elif k in nudges:
                    robot.nudge(*nudges[k])
                elif k == ord("z"):
                    if robot.free:
                        print("press c first (straighten), then o until the tip touches the paper, then z")
                        continue
                    table_z = float(robot.pose().z)
                    print(f"table height saved: z = {table_z*1000:.1f} mm")
                elif k == ord("x") and pix:
                    pix.pop(); xyz.pop(); print("removed last point")
                elif k == ord(" ") and state == "A":
                    photo = cam.fresh()
                    puck_px, _ = lab.find_puck(photo)
                    if puck_px is None:
                        print("puck not found in the photo - move it or tune the colour (step4)")
                    else:
                        state = "B"
                elif k == ord(" ") and state == "B":
                    if robot.free:
                        print("press c first (straighten), then o until the tip touches the top, then SPACE")
                        continue
                    p = robot.pose()
                    view_z = lab.load_setup().get("view_pose", [0, 0, 9])[2]
                    too_high = (p.z - table_z > 0.15) if table_z is not None else (p.z > view_z - 0.05)
                    if too_high:
                        print(f"tip is at {p.z*1000:.0f} mm - that is not on the object (still at the viewing pose?)."
                              " Bring the tip onto the object's top first.")
                        continue
                    pix.append(puck_px.tolist()); xyz.append([p.x, p.y, p.z])
                    print(f"point {len(pix)}: pixel {np.round(puck_px)} -> robot {np.round(np.array(xyz[-1])*1000, 1)} mm")
                    go_view(robot)
                    state = "A"
                elif k == ord("f"):
                    if len(pix) < 6 or table_z is None:
                        print("need >= 6 points AND the table height (z) before finishing"); continue
                    P3 = np.array(xyz)
                    if np.ptp(P3[:, 2]) >= 0.015:              # two heights -> full camera model
                        P = lab.fit_camera(pix, P3)
                        err = [np.linalg.norm(lab.Mapping.from_camera(P, q[2]).to_robot(p) - q[:2]) * 1000
                               for p, q in zip(pix, P3)]
                        np.savez(C.CALIB_FILE, P=P, view_joints=np.array(lab.load_setup()["view_joints"]))
                        print("camera model saved - works for objects of any height")
                    else:                                       # one height only -> plane at that height
                        H, _ = cv2.findHomography(np.float32(pix), np.float32(P3[:, :2]), 0)
                        m = lab.Mapping(np.linalg.inv(H))
                        err = [np.linalg.norm(m.to_robot(p) - q[:2]) * 1000 for p, q in zip(pix, P3)]
                        np.savez(C.CALIB_FILE, H=H, z=float(np.median(P3[:, 2])),
                                 view_joints=np.array(lab.load_setup()["view_joints"]))
                        print("WARNING: all points at one height -> only correct for objects of THIS height.")
                        print("         Add points with the object on a 3-5 cm box to make it work for any object.")
                    print("error per point (mm):", np.round(err, 1))
                    lab.save_setup(table_z=table_z)
                    print(f"SAVED {C.CALIB_FILE}. Errors under ~5 mm are good; larger -> redo the worst point.")
                    print("Next: step3_path.py")
                    break
            except lab.MoveFailed as e:
                print(f"Robot stopped ({e}). Collision cleared - lift the arm (u) or press m and move it by hand, then go on.")

    finally:
        cam.release(); cv2.destroyAllWindows(); robot.close()


if __name__ == "__main__":
    main()
