"""Realtime RGBD badminton detection and landing prediction entrypoint."""

import argparse
import csv
import datetime
import os
from collections import deque

import cv2
import numpy as np

from src.camera_simulation import CameraFrameEKF
from src.detect_2d import TrackNetThreeFrameDetector
from src.landing_predictor import integrate_camera_landing
from src.realsense_camera import RealSenseD455Camera
from src.rgbd_reconstruct import RGBDReconstructor


def _write_header(path, fieldnames):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    f = open(path, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    return f, writer


class RealtimeRGBDPipeline:
    def __init__(self, args):
        self.args = args
        self.detector = TrackNetThreeFrameDetector(
            args.weights,
            device=args.device,
            threshold=args.det_threshold,
            use_half=args.half,
        )
        self.reconstructor = RGBDReconstructor(
            min_depth=args.min_depth,
            max_depth=args.max_depth,
            depth_roi_radius=args.depth_roi_radius,
            min_depth_pixels=args.min_depth_pixels,
        )
        self.ekf = CameraFrameEKF(
            dt=1.0 / args.fps,
            gravity=(0.0, 9.81, 0.0),
            k=args.drag_k,
            measurement_noise=(args.measurement_noise_xy, args.measurement_noise_xy, args.measurement_noise_z),
        )
        self.ekf_initialized = False
        self.color_buffer = deque(maxlen=3)
        self.depth_buffer = deque(maxlen=3)
        self.frame_id_buffer = deque(maxlen=3)
        self.state_history = deque(maxlen=args.trajectory_window)
        self.output_dir = args.output_dir or self._default_output_dir()
        self.ground_y = args.ground_y
        self.trajectory_model = None
        self.trajectory_config = None
        self.trajectory_device = None
        if args.trajectory_weights:
            from src.trajectory_model import load_prediction_model

            self.trajectory_model, self.trajectory_config, self.trajectory_device = load_prediction_model(
                args.trajectory_weights,
                device=args.device,
            )

    @staticmethod
    def _default_output_dir():
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        return os.path.join("outputs", f"rgbd_run_{timestamp}")

    def _update_ekf(self, point3d):
        measurement = np.array([point3d.x, point3d.y, point3d.z], dtype=float)
        if not point3d.visible or np.any(~np.isfinite(measurement)):
            if self.ekf_initialized:
                self.ekf.predict()
                return self.ekf.x.copy(), False
            return np.full(6, np.nan, dtype=float), False

        if not self.ekf_initialized:
            self.ekf.set_initial_state(np.concatenate([measurement, np.zeros(3, dtype=float)]))
            self.ekf_initialized = True
            return self.ekf.x.copy(), True

        self.ekf.predict()
        used = self.ekf.update(measurement)
        return self.ekf.x.copy(), used

    def _predict_transformer_landing(self):
        if self.trajectory_model is None or len(self.state_history) < self.args.trajectory_window:
            return np.full(3, np.nan, dtype=float), np.full(3, np.nan, dtype=float)

        from src.trajectory_model import _adapt_feature_dim
        import torch

        window = np.asarray(self.state_history, dtype=np.float32)
        if np.any(~np.isfinite(window)):
            return np.full(3, np.nan, dtype=float), np.full(3, np.nan, dtype=float)

        input_dim = self.trajectory_config["input_dim"]
        window = _adapt_feature_dim(window, input_dim)
        x = torch.tensor(window.reshape(1, window.shape[0], window.shape[1]), dtype=torch.float32, device=self.trajectory_device)
        with torch.no_grad():
            _, landing_mu, landing_log_var = self.trajectory_model(x)
        return (
            landing_mu.detach().cpu().numpy()[0].astype(float),
            landing_log_var.detach().cpu().numpy()[0].astype(float),
        )

    def _process_chunk(self, detections_writer, points_writer, ekf_writer):
        detections = self.detector.detect_chunk(list(self.color_buffer), list(self.frame_id_buffer))

        for detection, depth_m in zip(detections, list(self.depth_buffer)):
            point3d = self.reconstructor.reconstruct(detection, depth_m)
            detections_writer.writerow(
                {
                    "Frame": detection.frame_id,
                    "U": detection.u,
                    "V": detection.v,
                    "Conf": detection.confidence,
                    "Visible": int(detection.visible),
                    "Depth": point3d.depth,
                    "DepthVisible": int(point3d.visible),
                    "Reason": point3d.reason,
                }
            )
            points_writer.writerow(point3d.as_csv_row())

            state, used = self._update_ekf(point3d)
            if np.all(np.isfinite(state)):
                self.state_history.append(state[:6].copy())

            landing, landing_time = integrate_camera_landing(
                state,
                ground_y=self.ground_y,
                dt=self.args.prediction_dt,
                drag_k=self.args.drag_k,
            )
            model_landing, model_log_var = self._predict_transformer_landing()
            ekf_writer.writerow(
                {
                    "Frame": detection.frame_id,
                    "UsedMeasurement": int(used),
                    "EKF_X": state[0],
                    "EKF_Y": state[1],
                    "EKF_Z": state[2],
                    "EKF_VX": state[3],
                    "EKF_VY": state[4],
                    "EKF_VZ": state[5],
                    "Landing_X": landing[0],
                    "Landing_Y": landing[1],
                    "Landing_Z": landing[2],
                    "Landing_Time": landing_time,
                    "Model_Landing_X": model_landing[0],
                    "Model_Landing_Y": model_landing[1],
                    "Model_Landing_Z": model_landing[2],
                    "Model_LogVar_X": model_log_var[0],
                    "Model_LogVar_Y": model_log_var[1],
                    "Model_LogVar_Z": model_log_var[2],
                }
            )

    def run(self):
        camera = RealSenseD455Camera(
            width=self.args.rs_width,
            height=self.args.rs_height,
            fps=self.args.rs_fps,
            serial=self.args.rs_serial,
            bag_path=self.args.bag_path,
            timeout_ms=self.args.rs_timeout_ms,
            enable_filters=self.args.depth_filters,
        )
        detections_file = points_file = ekf_file = None
        try:
            camera.open()
            self.reconstructor.set_intrinsics(camera.color_intrinsics)
            detections_file, detections_writer = _write_header(
                os.path.join(self.output_dir, "detections_2d.csv"),
                ["Frame", "U", "V", "Conf", "Visible", "Depth", "DepthVisible", "Reason"],
            )
            points_file, points_writer = _write_header(
                os.path.join(self.output_dir, "reconstructed_3d.csv"),
                ["Frame", "U", "V", "Depth", "3D_X", "3D_Y", "3D_Z", "Confidence", "Visibility", "Reason"],
            )
            ekf_file, ekf_writer = _write_header(
                os.path.join(self.output_dir, "ekf_landing_prediction.csv"),
                [
                    "Frame",
                    "UsedMeasurement",
                    "EKF_X",
                    "EKF_Y",
                    "EKF_Z",
                    "EKF_VX",
                    "EKF_VY",
                    "EKF_VZ",
                    "Landing_X",
                    "Landing_Y",
                    "Landing_Z",
                    "Landing_Time",
                    "Model_Landing_X",
                    "Model_Landing_Y",
                    "Model_Landing_Z",
                    "Model_LogVar_X",
                    "Model_LogVar_Y",
                    "Model_LogVar_Z",
                ],
            )

            print(f"RealSense D455 stream: {self.args.rs_width}x{self.args.rs_height}@{self.args.rs_fps}fps")
            print(f"Writing outputs to: {self.output_dir}")
            while self.args.max_frames <= 0 or camera.frame_id < self.args.max_frames:
                frame = camera.grab()
                if frame is None:
                    continue

                self.color_buffer.append(frame.color_bgr)
                self.depth_buffer.append(frame.depth_m)
                self.frame_id_buffer.append(frame.frame_id)

                if len(self.color_buffer) == 3:
                    self._process_chunk(detections_writer, points_writer, ekf_writer)
                    self.color_buffer.clear()
                    self.depth_buffer.clear()
                    self.frame_id_buffer.clear()

                if self.args.show:
                    depth_vis = cv2.applyColorMap(
                        cv2.convertScaleAbs(frame.depth_m, alpha=self.args.depth_vis_alpha),
                        cv2.COLORMAP_JET,
                    )
                    preview = cv2.hconcat(
                        [
                            cv2.resize(frame.color_bgr, (640, 360)),
                            cv2.resize(depth_vis, (640, 360)),
                        ]
                    )
                    cv2.imshow("RealSense D455 RGBD", preview)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        finally:
            camera.close()
            for f in (detections_file, points_file, ekf_file):
                if f is not None:
                    f.close()
            cv2.destroyAllWindows()


def parse_args():
    parser = argparse.ArgumentParser(description="Realtime RGBD badminton detection and landing prediction.")
    parser.add_argument("--weights", default="weights/model_best.pt", help="TrackNet model weights.")
    parser.add_argument("--fps", type=float, default=30.0, help="Frame rate used by EKF.")
    parser.add_argument("--rs_width", type=int, default=1280, help="RealSense color/depth stream width.")
    parser.add_argument("--rs_height", type=int, default=720, help="RealSense color/depth stream height.")
    parser.add_argument("--rs_fps", type=int, default=30, help="RealSense color/depth stream FPS.")
    parser.add_argument("--rs_serial", default=None, help="RealSense device serial number.")
    parser.add_argument("--rs_timeout_ms", type=int, default=5000, help="RealSense frame wait timeout in milliseconds.")
    parser.add_argument("--bag_path", default=None, help="Optional RealSense .bag file path for replay instead of live capture.")
    parser.add_argument("--depth_roi_radius", type=int, default=3, help="Radius around detected 2D point used for median depth sampling.")
    parser.add_argument("--min_depth_pixels", type=int, default=3, help="Minimum valid pixels required in the depth ROI.")
    parser.add_argument("--depth_filters", action="store_true", help="Enable RealSense spatial, temporal and hole-filling depth filters.")
    parser.add_argument("--depth_vis_alpha", type=float, default=25.0, help="Depth preview scaling used by cv2.convertScaleAbs.")
    parser.add_argument("--min_depth", type=float, default=0.05, help="Minimum valid depth in meters.")
    parser.add_argument("--max_depth", type=float, default=20.0, help="Maximum valid depth in meters.")
    parser.add_argument("--measurement_noise_xy", type=float, default=0.04, help="EKF measurement noise for RGBD X/Y in meters.")
    parser.add_argument("--measurement_noise_z", type=float, default=0.08, help="EKF measurement noise for RGBD Z/depth in meters.")
    parser.add_argument("--device", default=None, help="Torch device, e.g. cuda, cpu.")
    parser.add_argument("--half", action="store_true", help="Use CUDA AMP half precision for TrackNet inference.")
    parser.add_argument("--output_dir", default=None, help="Output directory.")
    parser.add_argument("--max_frames", type=int, default=0, help="Stop after N frames; 0 means run until q/Ctrl-C.")
    parser.add_argument("--show", action="store_true", help="Show RGBD preview.")
    parser.add_argument("--det_threshold", type=float, default=0.5, help="TrackNet heatmap confidence threshold.")
    parser.add_argument("--ground_y", type=float, default=0.75, help="Landing plane Y in camera coordinates, positive downward.")
    parser.add_argument("--drag_k", type=float, default=0.025, help="Quadratic drag coefficient.")
    parser.add_argument("--prediction_dt", type=float, default=1 / 240, help="Physics rollout timestep.")
    parser.add_argument("--trajectory_weights", default=None, help="Optional Transformer trajectory model weights.")
    parser.add_argument("--trajectory_window", type=int, default=20, help="EKF state window for Transformer landing prediction.")
    return parser.parse_args()


if __name__ == "__main__":
    RealtimeRGBDPipeline(parse_args()).run()
