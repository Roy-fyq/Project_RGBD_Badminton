from dataclasses import dataclass

import numpy as np

try:
    import pyrealsense2 as rs
except ImportError:  # pragma: no cover - handled at runtime on machines without librealsense.
    rs = None


@dataclass
class RealSenseRGBDFrame:
    frame_id: int
    color_bgr: np.ndarray
    depth_m: np.ndarray
    timestamp_ms: float
    intrinsics: object


class RealSenseD455Camera:
    """Read aligned color/depth frames from an Intel RealSense D455."""

    def __init__(
        self,
        width=1280,
        height=720,
        fps=30,
        serial=None,
        bag_path=None,
        timeout_ms=5000,
        enable_filters=False,
    ):
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.serial = serial
        self.bag_path = bag_path
        self.timeout_ms = int(timeout_ms)
        self.enable_filters = bool(enable_filters)

        self.pipeline = None
        self.profile = None
        self.align = None
        self.depth_scale = None
        self.color_intrinsics = None
        self.frame_id = 0
        self.spatial_filter = None
        self.temporal_filter = None
        self.hole_filling_filter = None

    @staticmethod
    def _require_realsense():
        if rs is None:
            raise RuntimeError(
                "pyrealsense2 is not installed. Install librealsense and run "
                "`pip install pyrealsense2` in this Python environment."
            )

    def open(self):
        self._require_realsense()

        self.pipeline = rs.pipeline()
        config = rs.config()
        if self.serial:
            config.enable_device(self.serial)
        if self.bag_path:
            rs.config.enable_device_from_file(config, self.bag_path, repeat_playback=False)

        config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
        config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)

        self.profile = self.pipeline.start(config)
        if self.bag_path:
            playback = self.profile.get_device().as_playback()
            playback.set_real_time(False)

        self.align = rs.align(rs.stream.color)
        depth_sensor = self.profile.get_device().first_depth_sensor()
        self.depth_scale = float(depth_sensor.get_depth_scale())

        color_stream = self.profile.get_stream(rs.stream.color).as_video_stream_profile()
        self.color_intrinsics = color_stream.get_intrinsics()

        if self.enable_filters:
            self.spatial_filter = rs.spatial_filter()
            self.temporal_filter = rs.temporal_filter()
            self.hole_filling_filter = rs.hole_filling_filter()

        return True

    def grab(self):
        if self.pipeline is None or self.align is None:
            raise RuntimeError("RealSenseD455Camera.open() must be called before grab().")

        try:
            frames = self.pipeline.wait_for_frames(self.timeout_ms)
        except RuntimeError:
            return None

        aligned_frames = self.align.process(frames)
        depth_frame = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()
        if not depth_frame or not color_frame:
            return None

        if self.enable_filters:
            depth_frame = self.spatial_filter.process(depth_frame)
            depth_frame = self.temporal_filter.process(depth_frame)
            depth_frame = self.hole_filling_filter.process(depth_frame)

        color_bgr = np.asanyarray(color_frame.get_data())
        depth_raw = np.asanyarray(depth_frame.get_data())
        depth_m = depth_raw.astype(np.float32) * self.depth_scale

        frame = RealSenseRGBDFrame(
            frame_id=self.frame_id,
            color_bgr=color_bgr,
            depth_m=depth_m,
            timestamp_ms=float(color_frame.get_timestamp()),
            intrinsics=self.color_intrinsics,
        )
        self.frame_id += 1
        return frame

    def close(self):
        if self.pipeline is not None:
            try:
                self.pipeline.stop()
            except RuntimeError:
                pass
        self.pipeline = None
        self.profile = None
        self.align = None
