"""The look -> place -> push cycle shared by step6 (you push) and step8 (policy pushes)."""
import glob
import os

import cv2
import numpy as np

import config as C
import lab
from features import behind_point, needs_replacing


class Session:
    def __init__(self, path):
        self.path = path
        self.obj = lab.object_profile()
        self.r_obj = self.obj["radius"]
        print(f"object: {self.obj['name']}  diameter {self.r_obj*2000:.0f} mm, height "
              f"{self.obj['height']*1000:.0f} mm, found by {self.obj['mode']}")
        self.mapping = lab.Mapping.load(self.obj["height"])
        self.robot = lab.Robot()
        self.cam = lab.Camera()
        self.s = None
        self.tip = None          # tip position where the last moves ended
        self.log = {"puck": [], "tip": [], "moves": [], "n_moves": []}

    def look(self):
        """Arm up to the viewing pose, photo, find the puck. Returns (photo, puck_xy or None, distance to line)."""
        self.robot.to_view()
        img = self.cam.fresh()
        px, _ = lab.find_puck(img)
        if px is None:
            return img, None, None
        puck = self.mapping.to_robot(px)
        self.s, dist = self.path.project(puck, self.s)
        return img, puck, dist

    def place(self, puck, force_behind=False):
        """Lower the tip: back where it stopped, or behind the puck if needed."""
        if self.tip is None or force_behind or needs_replacing(self.tip, puck, self.path, self.s, self.r_obj):
            target = behind_point(puck, self.path, self.s, self.r_obj)
        else:
            target = self.tip
        self.tip = self.robot.lower_at(target)
        return self.tip

    def move(self, step):
        self.tip = self.robot.push_to(self.tip + step)

    def record(self, puck, tip_start, moves):
        padded = np.zeros((C.MOVES_PER_LOOK, 2))
        for i, m in enumerate(moves[:C.MOVES_PER_LOOK]):
            padded[i] = m
        self.log["puck"].append(puck); self.log["tip"].append(tip_start)
        self.log["moves"].append(padded); self.log["n_moves"].append(len(moves))

    def at_goal(self, puck):
        return np.linalg.norm(puck - self.path.goal) < C.GOAL_TOL

    def save_demo(self, suffix=""):
        if not self.log["puck"]:
            print("nothing recorded"); return
        os.makedirs(C.DEMO_DIR, exist_ok=True)
        name = f"{C.DEMO_DIR}/demo_{len(glob.glob(C.DEMO_DIR + '/*.npz')):03d}{suffix}.npz"
        np.savez(name, **{k: np.array(v) for k, v in self.log.items()},
                 obj_radius=self.r_obj, obj_height=self.obj["height"], obj_name=self.obj["name"],
                 path_pts=self.path.pts, path_name=lab.load_setup().get("path_name", "unnamed"))
        print(f"SAVED {name} ({len(self.log['puck'])} photos)")

    def draw(self, img, puck, lines, planned=()):
        lab.draw_path(img, self.mapping, self.path)
        if puck is not None:
            c = self.mapping.to_pixel(puck)
            r = max(4, int(self.r_obj / self.mapping.metres_per_pixel(c)))
            cv2.circle(img, tuple(c), r, (0, 0, 255), 2)                # object outline at its real size
        if self.tip is not None:
            p = self.mapping.to_pixel(self.tip)
            cv2.circle(img, tuple(p), 6, (0, 165, 255), -1)
            q = self.tip.copy()
            for m in planned:                       # policy's planned moves as arrows
                a, q = self.mapping.to_pixel(q), q + m
                cv2.arrowedLine(img, tuple(a), tuple(self.mapping.to_pixel(q)), (255, 0, 255), 2, tipLength=0.4)
        return lab.put_lines(img, lines)

    def close(self):
        try:
            self.robot.to_view()
        except lab.MoveFailed as e:
            print(f"Robot stopped ({e}). Collision cleared.")
        finally:
            self.cam.release(); cv2.destroyAllWindows(); self.robot.close()
