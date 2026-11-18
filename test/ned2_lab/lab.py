"""Shared helpers: setup file, wrist camera, puck finder, pixel<->robot mapping, robot moves."""
import json
import os
import time

import cv2
import numpy as np

import config as C


# ---------------------------------------------------------------- terminal log
def _start_log():
    """Copy everything a lab script prints (also errors) into logs/<time>_<script>.txt,
    so the output can be read later, e.g. after switching back from the robot's Wi-Fi."""
    import sys
    from datetime import datetime
    script = os.path.basename(sys.argv[0]) if sys.argv and sys.argv[0] else ""
    if not script.endswith(".py") or getattr(sys.stdout, "_is_tee", False):
        return
    os.makedirs("logs", exist_ok=True)
    log = open(f"logs/{datetime.now():%Y%m%d_%H%M%S}_{script[:-3]}.txt", "a", encoding="utf-8", buffering=1)

    class Tee:
        _is_tee = True

        def __init__(self, stream):
            self.stream = stream

        def write(self, s):
            self.stream.write(s)
            try:
                log.write(s)
            except ValueError:
                pass
            return len(s)

        def flush(self):
            self.stream.flush()

        def __getattr__(self, name):
            return getattr(self.stream, name)

    sys.stdout, sys.stderr = Tee(sys.stdout), Tee(sys.stderr)


_start_log()

KEY_ENTER = (13, 10)
KEY_ESC = 27


# ---------------------------------------------------------------- setup.json
def load_setup():
    if os.path.exists(C.SETUP_FILE):
        with open(C.SETUP_FILE) as f:
            return json.load(f)
    return {}


def save_setup(**values):
    os.makedirs(C.DATA, exist_ok=True)
    setup = load_setup()
    setup.update(values)
    with open(C.SETUP_FILE, "w") as f:
        json.dump(setup, f, indent=2)
    return setup


def need(setup, key, step):
    if key not in setup:
        raise SystemExit(f"'{key}' missing in {C.SETUP_FILE} - run {step} first.")
    return setup[key]   


# ---------------------------------------------------------------- camera
class Camera:
    def __init__(self):
        self.cap = cv2.VideoCapture(C.CAMERA_INDEX, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, C.FRAME_SIZE[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, C.FRAME_SIZE[1])
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        ok, _ = self.cap.read()
        if not ok:
            raise SystemExit(f"Camera {C.CAMERA_INDEX} gives no image - check CAMERA_INDEX in config.py")
        s = load_setup()
        self.set_exposure(s.get("auto_exposure", False), s.get("exposure", C.START_EXPOSURE))

    def set_exposure(self, auto, value):
        self.auto, self.exposure = auto, value
        self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75 if auto else 0.25)
        if not auto:
            self.cap.set(cv2.CAP_PROP_EXPOSURE, value)

    def frame(self):
        ok, img = self.cap.read()
        if not ok:
            raise RuntimeError("camera read failed")
        return img

    def fresh(self, settle=0.4):
        """A frame taken AFTER the arm stopped (drops old buffered frames)."""
        time.sleep(settle)
        for _ in range(5):
            self.cap.grab()
        return self.frame()

    def release(self):
        self.cap.release()


# ---------------------------------------------------------------- object profile
def object_profile():
    """Size and detection mode of the CURRENT object (set by object_setup.py).
    Falls back to config.py when object_setup.py has not been run yet."""
    s = load_setup()
    return {"name": s.get("object_name", "unnamed"),
            "radius": float(s.get("object_radius", C.PUCK_RADIUS)),
            "height": float(s.get("object_height", C.PUCK_HEIGHT)),
            "mode": s.get("detect_mode", "colour")}


# ---------------------------------------------------------------- finding the object
def hsv_range():
    s = load_setup()
    return np.array(s.get("hsv_low", C.HSV_LOW)), np.array(s.get("hsv_high", C.HSV_HIGH))


def colour_mask(img, lo, hi):
    """White where the pixel is inside the HSV range. H low > H high = hue wraps around 0 (red)."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    lo, hi = np.asarray(lo), np.asarray(hi)
    if lo[0] <= hi[0]:
        return cv2.inRange(hsv, lo, hi)
    return cv2.inRange(hsv, lo, np.array([179, hi[1], hi[2]])) | \
        cv2.inRange(hsv, np.array([0, lo[1], lo[2]]), hi)


_bg = {"mtime": None, "img": None}


def background_photo():
    """The 'empty sheet' photo taken in object_setup.py (cached until the file changes)."""
    if not os.path.exists(C.BACKGROUND_FILE):
        return None
    t = os.path.getmtime(C.BACKGROUND_FILE)
    if _bg["mtime"] != t:
        _bg["img"], _bg["mtime"] = cv2.imread(C.BACKGROUND_FILE), t
    return _bg["img"]


def background_mask(img, thresh=None):
    """White where the image differs from the empty-sheet photo. Works for objects of ANY
    colour (also white / grey / black / metal), but only at the viewing pose and only while
    the sheet and the light stay as they were when the empty photo was taken."""
    bg = background_photo()
    if bg is None:
        raise SystemExit("Background mode but no empty-sheet photo - run object_setup.py, key b.")
    a = cv2.cvtColor(cv2.GaussianBlur(img, (7, 7), 0), cv2.COLOR_BGR2LAB).astype(np.int16)
    b = cv2.cvtColor(cv2.GaussianBlur(bg, (7, 7), 0), cv2.COLOR_BGR2LAB).astype(np.int16)
    d = np.abs(a - b)
    diff = d[..., 0] + d[..., 1] + d[..., 2]     # grey objects differ ONLY in brightness, so keep it
    mask = (diff > (thresh or C.BG_THRESH)).astype(np.uint8) * 255
    # a dark object lying on the black line is cut in two by it (that part is invisible):
    # close gaps up to about one line width so both halves become one blob again
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((C.BG_CLOSE, C.BG_CLOSE), np.uint8))


def roundness(c):
    """1.0 = perfect circle; a hand with fingers or an arm is far lower."""
    a, p = cv2.contourArea(c), cv2.arcLength(c, True)
    return 4 * np.pi * a / (p * p + 1e-9)


def biggest_blob(mask, expected_area=None):
    """Centre of the object's blob (its filled outline, so holes from glare or the line don't
    shift it) and the outline itself.
    expected_area (pixels): pick the blob that best matches the object's SIZE and is ROUND,
    so a hand, an arm or another red thing in the picture is ignored. Without it: biggest blob."""
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = [c for c in cnts if cv2.contourArea(c) >= C.MIN_BLOB_AREA]
    if not cnts:
        return None, None
    if expected_area:
        best, best_score = None, -1e9
        for c in cnts:
            ratio = cv2.contourArea(c) / expected_area
            rnd = roundness(c)
            # object seen from above: top + a bit of its side -> 0.4x .. 3x the top's area, fairly round
            if not (0.4 <= ratio <= 3.0) or rnd < 0.55:
                continue
            score = rnd - 0.5 * abs(np.log(ratio))      # round and the right size wins
            if score > best_score:
                best, best_score = c, score
        if best is None:
            return None, None
        c = best
    else:
        c = max(cnts, key=cv2.contourArea)
    m = cv2.moments(cv2.convexHull(c))
    return np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]]), c


_size = {"key": None, "area": None}


def calibration_fits():
    """False when the viewing pose was changed (step 1) AFTER the calibration (step 2) was made:
    then every pixel <-> robot conversion is wrong until step 2 is done again."""
    if not os.path.exists(C.CALIB_FILE):
        return False
    d = np.load(C.CALIB_FILE)
    view = load_setup().get("view_joints")
    if "view_joints" in d.files and view is not None:
        return float(np.max(np.abs(np.asarray(d["view_joints"]) - np.asarray(view)))) < 0.01
    view_jpg = os.path.join(C.DATA, "view.jpg")          # older calibration files: compare file times
    return not (os.path.exists(view_jpg) and os.path.getmtime(view_jpg) > os.path.getmtime(C.CALIB_FILE))


def expected_object_area(img_shape):
    """Area in pixels of the object's top seen from the viewing pose, or None before calibration
    (or when the calibration doesn't fit the viewing pose anymore -> no size check then).
    Cached until the calibration or the object changes."""
    if not os.path.exists(C.CALIB_FILE) or not calibration_fits():
        return None
    s = load_setup()
    key = (os.path.getmtime(C.CALIB_FILE), s.get("object_radius"), s.get("object_height"), s.get("table_z"))
    if _size["key"] != key:
        _size["key"], _size["area"] = key, None
        try:
            m = Mapping.load()
            centre = (img_shape[1] / 2, img_shape[0] / 2)
            r_px = object_profile()["radius"] / m.metres_per_pixel(centre)
            _size["area"] = float(np.pi * r_px * r_px)
        except (SystemExit, Exception):
            pass
    return _size["area"]


def find_puck(img, lo=None, hi=None):
    """Pixel centre of the object, or None. Also returns the mask.
    Passing lo/hi forces colour mode with that range (used by the tuning sliders)."""
    if lo is None and object_profile()["mode"] == "background":
        mask = background_mask(img)
    else:
        if lo is None:
            lo, hi = hsv_range()
        mask = colour_mask(img, lo, hi)
    centre, _ = biggest_blob(mask, expected_object_area(img.shape))
    return centre, mask


# ---------------------------------------------------------------- pixel <-> robot
def fit_camera(pix, xyz):
    """3x4 camera matrix P (pixel ~ P @ [x, y, z, 1]) from >= 6 points at >= 2 heights (DLT)."""
    pix, xyz = np.asarray(pix, float), np.asarray(xyz, float)

    def norm(pts):
        c = pts.mean(0)
        s = np.sqrt(pts.shape[1]) / (np.linalg.norm(pts - c, axis=1).mean() + 1e-12)
        T = np.eye(pts.shape[1] + 1)
        T[:-1, :-1] *= s
        T[:-1, -1] = -s * c
        return T

    T2, T3 = norm(pix), norm(xyz)
    ph = (T2 @ np.c_[pix, np.ones(len(pix))].T).T
    Xh = (T3 @ np.c_[xyz, np.ones(len(xyz))].T).T
    A = []
    for X, (u, v, _) in zip(Xh, ph):
        A.append(np.r_[X, np.zeros(4), -u * X])
        A.append(np.r_[np.zeros(4), X, -v * X])
    P = np.linalg.svd(np.array(A))[2][-1].reshape(3, 4)
    return np.linalg.inv(T2) @ P @ T3


class Mapping:
    """Pixel <-> robot (x, y) on a horizontal plane at robot height z.
    Used at the height of the object's TOP (that is what the camera sees).
    Only valid at the saved viewing pose."""

    def __init__(self, H_w2p):
        self.Hw2p, self.Hp2w = H_w2p, np.linalg.inv(H_w2p)

    @classmethod
    def from_camera(cls, P, z):
        return cls(np.column_stack([P[:, 0], P[:, 1], P[:, 2] * z + P[:, 3]]))

    @classmethod
    def load(cls, height=None):
        """height = height of the object above the paper (default: current object)."""
        if not os.path.exists(C.CALIB_FILE):
            raise SystemExit("No calibration yet - run step2_calibrate.py first.")
        if height is None:
            height = object_profile()["height"]
        if not calibration_fits():
            print("WARNING: the viewing pose was changed (step 1) after the calibration (step 2).\n"
                  "         All positions are wrong until you run step2_calibrate.py again.")
        z = need(load_setup(), "table_z", "step2_calibrate.py") + height
        d = np.load(C.CALIB_FILE)
        if "P" in d:
            return cls.from_camera(d["P"], z)
        # old style: one plane only, correct only for objects of the calibration height
        if "z" in d and abs(float(d["z"]) - z) > 0.005:
            print(f"WARNING: calibration was made at {float(d['z'])*1000:.0f} mm, this object's top is at "
                  f"{z*1000:.0f} mm -> positions will be off. Redo step2 with points at two heights.")
        return cls(np.linalg.inv(d["H"]))

    def to_robot(self, px):
        p = self.Hp2w @ np.array([px[0], px[1], 1.0])
        return p[:2] / p[2]

    def to_pixel(self, xy):
        p = self.Hw2p @ np.array([xy[0], xy[1], 1.0])
        return (p[:2] / p[2]).astype(int)

    def metres_per_pixel(self, px):
        px = np.asarray(px, float)
        a = self.to_robot(px)
        return 0.05 * (np.linalg.norm(self.to_robot(px + (10, 0)) - a) +
                       np.linalg.norm(self.to_robot(px + (0, 10)) - a))

    def image_dir(self, xy, key_dir):
        """Robot-frame unit vector that looks like 'up/left/down/right' in the photo at xy."""
        px = self.to_pixel(xy).astype(float)
        a, b = self.to_robot(px), self.to_robot(px + 20 * np.array(key_dir, float))
        d = b - a
        return d / (np.linalg.norm(d) + 1e-9)


# image directions for w/a/s/d (pixels: x right, y down)
WASD = {ord("w"): (0, -1), ord("a"): (-1, 0), ord("s"): (0, 1), ord("d"): (1, 0)}


# ---------------------------------------------------------------- robot
class MoveFailed(Exception):
    """The robot refused or aborted a move (collision, unreachable). Already cleared."""


def find_robot_ip(timeout=1.5):
    """First address from config.ROBOT_IPS where the robot answers (cable first, then hotspot)."""
    import socket
    ips = getattr(C, "ROBOT_IPS", None) or (C.ROBOT_IP,)
    for ip in ips:
        try:
            with socket.create_connection((ip, getattr(C, "ROBOT_PORT", 40001)), timeout=timeout):
                return ip
        except OSError:
            continue
    raise SystemExit("Robot not found. Tried: " + ", ".join(ips) + "\n"
                     " - network cable: plugged in at both ends? robot switched on and fully started (~1 min)?\n"
                     " - or Wi-Fi: laptop on 'Niryo Hotspot 49-04d-083' (OUR robot, not the other one)?\n"
                     " - another script still connected? (one at a time)")


class Robot:
    def __init__(self, calibrate=True):
        from pyniryo import NiryoRobot
        ip = find_robot_ip()
        print(f"Connecting to robot at {ip} ({'cable' if ip.startswith('169.254') else 'Wi-Fi hotspot'}) ...")
        try:
            self.r = NiryoRobot(ip)
        except Exception as e:
            raise SystemExit(f"Cannot connect ({e}).\n - another script still connected? (one at a time)\n"
                             " - restart the robot")
        self.clear_collision()                # a collision from an earlier run blocks every move
        if calibrate:
            self.r.calibrate_auto()
        self.r.set_arm_max_velocity(C.ARM_SPEED)
        self.free = False
        s = load_setup()
        self.table_z = s.get("table_z")
        self.bounds = s.get("bounds")         # [xmin, xmax, ymin, ymax], set by step3
        h = object_profile()["height"]
        # push at most halfway up the object (short objects), travel well above its top (tall ones)
        self.push_h = min(C.PUSH_HEIGHT, max(0.004, 0.5 * h))
        self.travel_h = max(C.TRAVEL_HEIGHT, h + 0.03)

    # -- reading
    def pose(self):
        return self.r.get_pose()

    def tip(self):
        p = self.r.get_pose()
        return np.array([p.x, p.y])

    def joints(self):
        return [float(j) for j in self.r.get_joints()]

    # -- modes
    def free_motion(self, on):
        self.r.set_learning_mode(on)
        self.free = on

    def clear_collision(self):
        try:
            self.r.clear_collision_detected()
        except Exception:
            pass

    def _do(self, move):
        """Run one move. On a collision / abort: clear it (so the next move works) and raise MoveFailed."""
        from pyniryo.api.exceptions import NiryoRobotException
        try:
            move()
        except NiryoRobotException as e:
            self.clear_collision()
            raise MoveFailed(str(e).strip().splitlines()[-1].strip()) from None

    # -- raw moves
    def _pose(self, x, y, z):
        from pyniryo import PoseObject
        pose = PoseObject(float(x), float(y), float(z), *C.POINT_DOWN)
        self._do(lambda: self.r.move(pose) if hasattr(self.r, "move") else self.r.move_pose(pose))

    def move_joints(self, joints):
        try:
            from pyniryo import JointsPosition
            target = JointsPosition(*joints)
            self._do(lambda: self.r.move(target))
        except (ImportError, AttributeError, TypeError):
            self._do(lambda: self.r.move_joints(joints))

    def straighten(self, lift=0.015):
        """Tool straight down, fixed wrist turn; robot holds the pose afterwards.
        Lifts 1.5 cm first: turning the tool while its tip touches the paper or the
        object causes a collision stop. Lower again with the nudge keys."""
        p = self.pose()
        self.free_motion(False)
        self._pose(p.x, p.y, p.z + lift)

    def nudge(self, dx=0.0, dy=0.0, dz=0.0):
        """Small step, KEEPING the tool's current angle (after c it already points down).
        Forcing 'straight down' on every nudge made the planner fail ('MoveIt failed to compute the plan')."""
        from pyniryo import PoseObject
        p = self.pose()
        self.free_motion(False)
        target = PoseObject(p.x + dx, p.y + dy, p.z + dz, p.roll, p.pitch, p.yaw)
        self._do(lambda: self.r.move(target) if hasattr(self.r, "move") else self.r.move_pose(target))

    # -- safe moves (need table height)
    def _z(self, height):
        if self.table_z is None:
            raise SystemExit("Table height unknown - run step2_calibrate.py (key z).")
        return self.table_z + height

    def clamp(self, xy):
        if self.bounds is None:
            return np.asarray(xy, float)
        x0, x1, y0_, y1 = self.bounds
        return np.array([np.clip(xy[0], x0, x1), np.clip(xy[1], y0_, y1)])

    def push_to(self, xy):
        xy = self.clamp(xy)
        self._pose(xy[0], xy[1], self._z(self.push_h))
        return xy

    def lower_at(self, xy):
        """Travel above xy, then go straight down to pushing height."""
        xy = self.clamp(xy)
        self._pose(xy[0], xy[1], self._z(self.travel_h))
        self._pose(xy[0], xy[1], self._z(self.push_h))
        return xy

    def raise_to(self, z):
        """Straight up to height z, KEEPING the tool's current angle. Turning the tool
        down near the table or the robot's own body causes a collision stop."""
        from pyniryo import PoseObject
        p = self.pose()
        if p.z >= z:
            return
        target = PoseObject(p.x, p.y, float(z), p.roll, p.pitch, p.yaw)
        self._do(lambda: self.r.move(target) if hasattr(self.r, "move") else self.r.move_pose(target))

    def lift(self):
        if self.table_z is not None:
            self.raise_to(self._z(self.travel_h))

    def to_view(self):
        """Up, then to the viewing pose. If lifting is refused (e.g. folded rest pose right
        after start), go there with a joint move directly - the viewing pose is high up."""
        try:
            self.lift()
        except MoveFailed as e:
            print(f"(lift skipped: {e})")
        self.move_joints(need(load_setup(), "view_joints", "step1_view.py"))

    def close(self):
        try:
            if self.free:
                self.free_motion(False)
        finally:
            self.r.close_connection()


# ---------------------------------------------------------------- drawing
def put_lines(img, lines, color=(0, 255, 255)):
    for i, t in enumerate(lines):
        y = 22 + 20 * i
        cv2.putText(img, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(img, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return img


_paper = {"key": None, "m": None}


def paper_mapping(fallback):
    """Mapping at PAPER height (the black line lies on the paper, not at the object's top).
    Falls back to the given mapping with an old one-height calibration."""
    try:
        key = (os.path.getmtime(C.CALIB_FILE), load_setup().get("table_z"))
        if _paper["key"] != key:
            d = np.load(C.CALIB_FILE)
            _paper["key"] = key
            _paper["m"] = Mapping.load(height=0.0) if "P" in d else None
        return _paper["m"] or fallback
    except (OSError, SystemExit):
        return fallback


def draw_path(img, mapping, path, color=(0, 200, 0)):
    mapping = paper_mapping(mapping)
    pts = np.array([mapping.to_pixel(p) for p in path.pts[::2]], np.int32)
    cv2.polylines(img, [pts], False, color, 2)
    cv2.circle(img, tuple(mapping.to_pixel(path.start)), 7, (0, 200, 0), -1)
    cv2.drawMarker(img, tuple(mapping.to_pixel(path.goal)), (0, 0, 255), cv2.MARKER_STAR, 18, 2)
    return img


def key(wait=20):
    return cv2.waitKey(wait) & 0xFF
