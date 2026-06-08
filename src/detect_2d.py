from dataclasses import dataclass

import cv2
import numpy as np
import torch

from src.model import TrackNetV2


MODEL_HEIGHT = 360
MODEL_WIDTH = 640


@dataclass
class Detection2D:
    frame_id: int
    u: float
    v: float
    confidence: float
    visible: bool


class TrackNetThreeFrameDetector:
    """Run TrackNet on non-overlapping 3-frame chunks.

    The model input is frames [0, 1, 2] stacked as 9 channels. The output is
    three heatmaps, one for each input frame, so each call returns three 2D
    detections aligned with the supplied frame_ids.
    """

    def __init__(
        self,
        weights_path,
        device=None,
        threshold=0.5,
        input_height=MODEL_HEIGHT,
        input_width=MODEL_WIDTH,
        use_half=False,
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.use_half = bool(use_half and self.device.type == "cuda")
        self.threshold = float(threshold)
        self.input_height = int(input_height)
        self.input_width = int(input_width)
        self.model = TrackNetV2(in_dim=9, out_dim=3).to(self.device)
        checkpoint = torch.load(weights_path, map_location=self.device)
        state_dict = self._state_dict_from_checkpoint(checkpoint)
        self.model.load_state_dict(state_dict)
        self.model.eval()

    @staticmethod
    def _state_dict_from_checkpoint(checkpoint):
        if isinstance(checkpoint, dict):
            state_dict = checkpoint.get("state_dict") or checkpoint.get("model_state_dict") or checkpoint
        else:
            state_dict = checkpoint
        if state_dict and all(str(key).startswith("module.") for key in state_dict):
            state_dict = {key.replace("module.", "", 1): value for key, value in state_dict.items()}
        return state_dict

    def _prepare_input(self, frames):
        channels = []
        for frame in frames:
            resized = cv2.resize(frame, (self.input_width, self.input_height))
            if resized.ndim == 2:
                resized = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
            elif resized.ndim == 3 and resized.shape[2] == 1:
                resized = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            chw = np.moveaxis(rgb, -1, 0).astype(np.float32) / 255.0
            channels.append(chw)
        stacked = np.concatenate(channels, axis=0)
        return torch.from_numpy(stacked).unsqueeze(0).to(self.device)

    def detect_chunk(self, frames, frame_ids):
        if len(frames) != 3 or len(frame_ids) != 3:
            raise ValueError("TrackNetThreeFrameDetector requires exactly 3 frames and 3 frame_ids.")

        original_h, original_w = frames[0].shape[:2]
        x_scale = original_w / float(self.input_width)
        y_scale = original_h / float(self.input_height)

        with torch.no_grad(), torch.amp.autocast("cuda", enabled=self.use_half):
            heatmaps = self.model(self._prepare_input(frames))[0].detach().cpu().numpy()

        detections = []
        for idx, heatmap in enumerate(heatmaps):
            u, v, confidence, visible = heatmap_to_detection(
                heatmap,
                threshold=self.threshold,
                x_scale=x_scale,
                y_scale=y_scale,
            )
            detections.append(
                Detection2D(
                    frame_id=int(frame_ids[idx]),
                    u=u,
                    v=v,
                    confidence=confidence,
                    visible=visible,
                )
            )
        return detections


def heatmap_to_detection(heatmap, threshold=0.5, x_scale=1.0, y_scale=1.0):
    confidence = float(np.nanmax(heatmap))
    if not np.isfinite(confidence) or confidence < threshold:
        return 0.0, 0.0, confidence, False

    binary = (heatmap >= threshold).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        max_index = int(np.nanargmax(heatmap))
        y, x = np.unravel_index(max_index, heatmap.shape)
        return float(x * x_scale), float(y * y_scale), confidence, True

    contour = max(contours, key=cv2.contourArea)
    moments = cv2.moments(contour)
    if abs(moments["m00"]) > 1e-9:
        x = moments["m10"] / moments["m00"]
        y = moments["m01"] / moments["m00"]
    else:
        x, y, w, h = cv2.boundingRect(contour)
        x = x + w / 2.0
        y = y + h / 2.0
    return float(x * x_scale), float(y * y_scale), confidence, True
