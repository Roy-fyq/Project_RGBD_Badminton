from dataclasses import dataclass

import numpy as np


@dataclass
class RGBDPoint3D:
    frame_id: int
    u: float
    v: float
    depth: float
    x: float
    y: float
    z: float
    confidence: float
    visible: bool
    reason: str = ""

    def as_csv_row(self):
        return {
            "Frame": self.frame_id,
            "U": self.u,
            "V": self.v,
            "Depth": self.depth,
            "3D_X": self.x,
            "3D_Y": self.y,
            "3D_Z": self.z,
            "Confidence": self.confidence,
            "Visibility": int(self.visible),
            "Reason": self.reason,
        }


class RGBDReconstructor:
    """Convert color-image detections and aligned depth into camera-frame 3D points."""

    def __init__(
        self,
        intrinsics=None,
        min_depth=0.05,
        max_depth=20.0,
        depth_roi_radius=3,
        min_depth_pixels=3,
    ):
        self.intrinsics = intrinsics
        self.min_depth = float(min_depth)
        self.max_depth = float(max_depth)
        self.depth_roi_radius = int(depth_roi_radius)
        self.min_depth_pixels = int(min_depth_pixels)

    def set_intrinsics(self, intrinsics):
        self.intrinsics = intrinsics

    @staticmethod
    def _intrinsic_value(intrinsics, name):
        if isinstance(intrinsics, dict):
            return float(intrinsics[name])
        return float(getattr(intrinsics, name))

    def _empty(self, detection, reason, depth=np.nan, point=None):
        if point is None:
            point = (np.nan, np.nan, np.nan)
        return RGBDPoint3D(
            frame_id=int(detection.frame_id),
            u=float(detection.u),
            v=float(detection.v),
            depth=float(depth),
            x=float(point[0]),
            y=float(point[1]),
            z=float(point[2]),
            confidence=float(detection.confidence),
            visible=False,
            reason=reason,
        )

    def _sample_depth(self, depth_m, u, v):
        h, w = depth_m.shape[:2]
        px = int(round(float(u)))
        py = int(round(float(v)))
        if px < 0 or py < 0 or px >= w or py >= h:
            return np.nan, 0, "pixel_out_of_bounds"

        r = max(self.depth_roi_radius, 0)
        x0 = max(px - r, 0)
        x1 = min(px + r + 1, w)
        y0 = max(py - r, 0)
        y1 = min(py + r + 1, h)
        roi = depth_m[y0:y1, x0:x1]
        valid = roi[np.isfinite(roi) & (roi >= self.min_depth) & (roi <= self.max_depth)]
        if valid.size < self.min_depth_pixels:
            return np.nan, int(valid.size), "invalid_depth"
        return float(np.median(valid)), int(valid.size), "ok"

    def reconstruct(self, detection, depth_m, intrinsics=None):
        intrinsics = intrinsics or self.intrinsics
        if not detection.visible:
            return self._empty(detection, "missing_2d_detection")
        if intrinsics is None:
            return self._empty(detection, "missing_intrinsics")
        if depth_m is None or depth_m.size == 0:
            return self._empty(detection, "missing_depth_frame")

        depth, _, reason = self._sample_depth(depth_m, detection.u, detection.v)
        if reason != "ok":
            return self._empty(detection, reason, depth=depth)

        fx = self._intrinsic_value(intrinsics, "fx")
        fy = self._intrinsic_value(intrinsics, "fy")
        cx = self._intrinsic_value(intrinsics, "ppx")
        cy = self._intrinsic_value(intrinsics, "ppy")
        if abs(fx) < 1e-12 or abs(fy) < 1e-12:
            return self._empty(detection, "invalid_intrinsics", depth=depth)

        x = (float(detection.u) - cx) * depth / fx
        y = (float(detection.v) - cy) * depth / fy
        z = depth
        point = np.asarray([x, y, z], dtype=float)
        if np.any(~np.isfinite(point)):
            return self._empty(detection, "deprojection_failed", depth=depth)

        return RGBDPoint3D(
            frame_id=int(detection.frame_id),
            u=float(detection.u),
            v=float(detection.v),
            depth=depth,
            x=float(x),
            y=float(y),
            z=float(z),
            confidence=float(detection.confidence),
            visible=True,
            reason="ok",
        )
