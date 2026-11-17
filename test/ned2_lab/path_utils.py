"""The black dashed line, represented as a smooth curve the robot can reason about.

Key idea: the line crosses itself, so "closest point on the line" is ambiguous at
the crossing. We therefore track *progress* s (metres travelled along the line)
and only search for the closest point in a small window around the previous s.
"""
import numpy as np


class PushPath:
    def __init__(self, points, spacing=0.004, smooth=5):
        pts = np.asarray(points, dtype=float)[:, :2]
        pts = self._dedupe(pts)
        if smooth > 1 and len(pts) > smooth:
            k = np.ones(smooth) / smooth
            pad = smooth // 2
            padded = np.pad(pts, ((pad, pad), (0, 0)), mode="edge")
            pts = np.stack([np.convolve(padded[:, i], k, mode="valid") for i in range(2)], 1)
        # resample at equal arc length
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        s_raw = np.concatenate([[0.0], np.cumsum(seg)])
        self.length = float(s_raw[-1])
        self.s = np.arange(0.0, self.length, spacing)
        self.s = np.append(self.s, self.length)
        self.pts = np.stack([np.interp(self.s, s_raw, pts[:, i]) for i in range(2)], 1)
        tang = np.gradient(self.pts, axis=0)
        self.tangents = tang / (np.linalg.norm(tang, axis=1, keepdims=True) + 1e-12)

    @classmethod
    def from_waypoints(cls, waypoints, n=800):
        """Smooth curve through sparse points (e.g. puck positions placed along the line)."""
        from scipy.interpolate import CubicSpline
        w = cls._dedupe(np.asarray(waypoints, float)[:, :2], min_dist=0.005)
        u = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(w, axis=0), axis=1))])
        cs = CubicSpline(u, w)
        return cls(cs(np.linspace(0, u[-1], n)), smooth=1)

    @staticmethod
    def _dedupe(pts, min_dist=1e-3):
        keep = [pts[0]]
        for p in pts[1:]:
            if np.linalg.norm(p - keep[-1]) >= min_dist:
                keep.append(p)
        return np.array(keep)

    @property
    def start(self):
        return self.pts[0]

    @property
    def goal(self):
        return self.pts[-1]

    def _idx(self, s):
        return int(np.clip(round(s / self.length * (len(self.s) - 1)), 0, len(self.s) - 1))

    def point(self, s):
        s = np.clip(s, 0.0, self.length)
        return np.array([np.interp(s, self.s, self.pts[:, i]) for i in range(2)])

    def tangent(self, s):
        return self.tangents[self._idx(s)]

    def project(self, p, s_prev=None, back=0.03, fwd=0.06):
        """Progress s of the closest path point to p, searched near s_prev."""
        if s_prev is None:
            lo, hi = 0, len(self.s)
        else:
            lo = max(0, self._idx(s_prev - back))
            hi = min(len(self.s), self._idx(s_prev + fwd) + 1)
        d = np.linalg.norm(self.pts[lo:hi] - p, axis=1)
        i = lo + int(np.argmin(d))
        return float(self.s[i]), float(d[i - lo])

    def frame(self, s):
        """Rotation matrix world -> path frame (row 0 = along line, row 1 = left of line)."""
        t = self.tangent(s)
        return np.array([[t[0], t[1]], [-t[1], t[0]]])

    def save(self, filename, **extra):
        np.savez(filename, pts=self.pts, **extra)

    @classmethod
    def load(cls, filename):
        data = np.load(filename)
        return cls(data["pts"], smooth=1), {k: data[k] for k in data.files if k != "pts"}


def figure_eight_like(n=600):
    """A self-crossing test path shaped like the one on the paper (for the simulator).
    Control points are (x, y) in the robot base frame; the line crosses itself once."""
    from scipy.interpolate import CubicSpline
    ctrl = np.array([(0.22, 0.09), (0.26, 0.05), (0.30, 0.00), (0.34, -0.05), (0.38, -0.07),
                     (0.405, -0.03), (0.39, 0.01), (0.345, 0.02), (0.30, 0.00), (0.26, -0.035),
                     (0.22, -0.07)])
    u = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(ctrl, axis=0), axis=1))])
    cs = CubicSpline(u, ctrl)
    return cs(np.linspace(0, u[-1], n))
