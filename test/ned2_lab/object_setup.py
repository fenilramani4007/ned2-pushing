"""OBJECT SETUP - run this every time you use a NEW object (other colour or size).
Run it after step1 (colour only) and again after step2 (then it also checks the size).

The arm goes to the viewing pose and shows the live camera.
  click    click on the object -> its colour is learned (more clicks = more samples,
           click the bright AND the shadowed part)
  r        forget the clicks and start again
  + / -    colour range wider / narrower
  b        take the 'empty sheet' photo (take the object OFF the sheet first).
           Needed for objects without a clear colour (white, grey, black, metal):
           they are found by comparing with this photo
  m        switch detection: colour <-> background
  s        save, then type the object's name and size in the terminal
  q / Esc  quit without saving
Good: ONLY the object is white in the mask. Move it around the sheet and check it stays found.
"""
import cv2
import numpy as np

import config as C
import lab


def learn_colour(samples, widen=1.0):
    """HSV range from clicked pixels (N x 3, OpenCV HSV). Handles red (hue wraps around 0).
    Returns lo, hi, colourful (False = too grey for colour detection)."""
    p = np.asarray(samples, float)
    ang = p[:, 0] * np.pi / 90                                 # hue 0..179 -> angle 0..2pi
    mean = (np.arctan2(np.sin(ang).mean(), np.cos(ang).mean()) * 90 / np.pi) % 180
    dev = np.abs((p[:, 0] - mean + 90) % 180 - 90)              # circular distance to the mean hue
    spread = min((np.percentile(dev, 95) * 1.5 + 6) * widen, 40)
    s_lo = max(30, np.percentile(p[:, 1], 5) * 0.6 / widen)
    v_lo = max(30, np.percentile(p[:, 2], 5) * 0.5 / widen)
    lo = [int(round(mean - spread)) % 180, int(s_lo), int(v_lo)]
    hi = [int(round(mean + spread)) % 180, 255, 255]
    return lo, hi, bool(np.median(p[:, 1]) >= 60)


def estimate_diameter(img, mask, mapping):
    """Object diameter in metres from the camera, or None. Uses the ellipse's short axis:
    the long axis also contains the object's side, seen at an angle."""
    _, c = lab.biggest_blob(mask)
    if c is None or len(c) < 5:
        return None
    (cx, cy), axes, _ = cv2.fitEllipse(c)
    return min(axes) * mapping.metres_per_pixel((cx, cy))


def ask(prompt, default):
    while True:
        t = input(f"{prompt} [{default}]: ").strip()
        if not t:
            return default
        try:
            return type(default)(t)
        except ValueError:
            print("please type a number")


def main():
    setup = lab.load_setup()
    lab.need(setup, "view_joints", "step1_view.py")
    calibrated = "table_z" in setup and lab.os.path.exists(C.CALIB_FILE)
    robot = lab.Robot()
    cam = lab.Camera()
    print(__doc__)
    robot.to_view()
    prof = lab.object_profile()
    lo, hi = [list(map(int, v)) for v in lab.hsv_range()]
    mode, samples, widen, colourful = prof["mode"], [], 1.0, True
    click = {"pt": None}
    win = "OBJECT SETUP"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, lambda ev, x, y, *_: click.update(pt=(x, y)) if ev == cv2.EVENT_LBUTTONDOWN else None)
    try:
        while True:
            img = cam.frame()
            if click["pt"] is not None:
                x, y = click["pt"]; click["pt"] = None
                hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
                samples += hsv[max(0, y - 6):y + 7, max(0, x - 6):x + 7].reshape(-1, 3).tolist()
                mode = "colour"
            if samples:
                lo, hi, colourful = learn_colour(samples, widen)
            try:
                mask = lab.background_mask(img) if mode == "background" else lab.colour_mask(img, lo, hi)
            except SystemExit:
                mask = np.zeros(img.shape[:2], np.uint8)
            centre, cnt = lab.biggest_blob(mask)
            view = img.copy()
            if cnt is not None:
                cv2.drawContours(view, [cnt], -1, (0, 255, 0), 2)
            lines = [f"mode: {mode}   " + (f"H {lo[0]}-{hi[0]}  S>{lo[1]}  V>{lo[2]}" if mode == "colour"
                                          else ("empty photo OK" if lab.background_photo() is not None
                                                else "NO empty photo yet - remove object, press b")),
                     "object found (green outline)" if centre is not None else "object NOT found",
                     "click object | r reset | +/- range | b empty photo | m mode | s save | q quit"]
            if mode == "colour" and samples and not colourful:
                lines.append("little colour -> use background mode: remove object, b, then m")
            cv2.imshow(win, lab.put_lines(view, lines))
            cv2.imshow("mask (only the object should be white)", mask)
            k = lab.key()
            try:
                if k in (ord("q"), lab.KEY_ESC):
                    print("quit - nothing saved"); break
                elif k == ord("r"):
                    samples, widen = [], 1.0
                elif k in (ord("+"), ord("=")):
                    widen = min(widen + 0.2, 3.0)
                elif k == ord("-"):
                    widen = max(widen - 0.2, 0.4)
                elif k == ord("b"):
                    lab.os.makedirs(C.DATA, exist_ok=True)
                    cv2.imwrite(C.BACKGROUND_FILE, cam.fresh())
                    print(f"empty-sheet photo saved -> {C.BACKGROUND_FILE} (retake it when the sheet or light changes)")
                elif k == ord("m"):
                    mode = "background" if mode == "colour" else "colour"
                elif k == ord("s"):
                    if centre is None:
                        print("object not found - fix detection before saving"); continue
                    name = input("Object name (e.g. red_cylinder) [%s]: " % prof["name"]).strip() or prof["name"]
                    h_mm = ask("Object HEIGHT in mm (ruler)", round(prof["height"] * 1000, 1))
                    default_d = round(prof["radius"] * 2000, 1)
                    if calibrated:
                        est = estimate_diameter(img, mask, lab.Mapping.load(h_mm / 1000))
                        if est is not None:
                            print(f"camera measures the diameter as about {est*1000:.0f} mm")
                            default_d = round(est * 1000, 1)
                    d_mm = ask("Object DIAMETER in mm (ruler)", default_d)
                    lab.save_setup(object_name=name, detect_mode=mode, hsv_low=lo, hsv_high=hi,
                                   object_radius=d_mm / 2000, object_height=h_mm / 1000)
                    print(f"SAVED object '{name}': {d_mm:.0f} mm wide, {h_mm:.0f} mm high, found by {mode}.")
                    if not calibrated:
                        print("Next: step2_calibrate.py (then run this again to check the size).")
                    break
            except lab.MoveFailed as e:
                print(f"Robot stopped ({e}). Collision cleared - try again.")

    finally:
        cam.release(); cv2.destroyAllWindows(); robot.close()


if __name__ == "__main__":
    main()
