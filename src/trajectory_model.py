import math
import os

import numpy as np
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=500):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float()
            * (-math.log(torch.tensor(10000.0)) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1), :]


class TrajectoryTransformerProb(nn.Module):
    def __init__(
        self,
        input_dim=6,
        d_model=128,
        nhead=8,
        num_layers=4,
        dim_feedforward=512,
        rollout_frames=21,
        landing_out_dim=6,
    ):
        super().__init__()
        self.rollout_frames = rollout_frames
        self.embedding = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=0.1,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.decoder = nn.Linear(d_model, input_dim)
        self.traj_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Linear(128, self.rollout_frames * 3),
        )
        self.landing_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Linear(128, landing_out_dim),
        )

    def forward(self, x_window):
        x = self.embedding(x_window)
        x = self.pos_encoder(x)
        memory = self.transformer_encoder(x)
        sequence_representation = memory[:, -1, :]

        flat_future_traj = self.traj_head(sequence_representation)
        future_traj = flat_future_traj.view(-1, self.rollout_frames, 3)

        landing_params = self.landing_head(sequence_representation)
        mu = landing_params[:, :3]
        if landing_params.shape[1] >= 6:
            log_var = landing_params[:, 3:6]
        else:
            log_var = torch.zeros_like(mu)
        return future_traj, mu, log_var


def _state_dict_from_checkpoint(checkpoint):
    if isinstance(checkpoint, dict):
        return checkpoint.get("state_dict") or checkpoint.get("model_state_dict") or checkpoint
    return checkpoint


def _infer_model_config(state_dict):
    input_dim = int(state_dict["embedding.weight"].shape[1])
    d_model = int(state_dict["embedding.weight"].shape[0])
    rollout_frames = int(state_dict["traj_head.2.weight"].shape[0] // 3)
    landing_out_dim = int(state_dict["landing_head.2.weight"].shape[0])

    layer_indices = []
    prefix = "transformer_encoder.layers."
    for key in state_dict:
        if key.startswith(prefix):
            rest = key[len(prefix) :]
            layer_idx = rest.split(".", 1)[0]
            if layer_idx.isdigit():
                layer_indices.append(int(layer_idx))
    num_layers = max(layer_indices) + 1 if layer_indices else 4

    in_proj_weight = state_dict.get("transformer_encoder.layers.0.self_attn.in_proj_weight")
    nhead = 8
    if in_proj_weight is not None:
        # PyTorch does not store nhead in the state dict. Keep the trained
        # default unless the checkpoint cannot be loaded by the caller.
        _ = in_proj_weight

    return {
        "input_dim": input_dim,
        "d_model": d_model,
        "nhead": nhead,
        "num_layers": num_layers,
        "rollout_frames": rollout_frames,
        "landing_out_dim": landing_out_dim,
    }


def load_prediction_model(model_file, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    checkpoint = torch.load(model_file, map_location=device)
    state_dict = _state_dict_from_checkpoint(checkpoint)
    config = _infer_model_config(state_dict)

    model = TrajectoryTransformerProb(**config).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model, config, device


def _adapt_feature_dim(window, input_dim):
    if window.shape[1] == input_dim:
        return window
    if window.shape[1] > input_dim:
        return window[:, :input_dim]

    padded = np.zeros((window.shape[0], input_dim), dtype=window.dtype)
    padded[:, : window.shape[1]] = window
    return padded


def _observed_landing_index(data, landing_y_threshold=0.03):
    if "observations" not in data.files or "ground_y" not in data.files:
        return None, None

    observations = data["observations"][0]
    ground_y = float(data["ground_y"][0])
    if "observed_mask" in data.files:
        observed_mask = data["observed_mask"][0].astype(bool)
    else:
        observed_mask = np.all(np.isfinite(observations), axis=1)

    valid = observed_mask & np.all(np.isfinite(observations), axis=1)
    landing_candidates = np.where(valid & (observations[:, 1] >= ground_y - landing_y_threshold))[0]
    if len(landing_candidates) == 0:
        return None, ground_y
    return int(landing_candidates[0]), ground_y


def predict_from_smoothed_npz(
    npz_file,
    model_file,
    output_dir,
    window_size=20,
    device=None,
    stop_at_observed_landing=True,
    landing_y_threshold=0.03,
):
    os.makedirs(output_dir, exist_ok=True)
    data = np.load(npz_file)
    smoothed = data["X_data_smoothed"][0]
    frames = data["frames"] if "frames" in data.files else np.arange(len(smoothed))
    observed_landing_idx, ground_y = _observed_landing_index(
        data,
        landing_y_threshold=landing_y_threshold,
    )

    prediction_stop_idx = len(smoothed)
    observed_landing_frame = -1
    observed_landing_point = np.full(3, np.nan, dtype=float)
    if observed_landing_idx is not None:
        observed_landing_frame = int(frames[observed_landing_idx])
        if "observations" in data.files:
            observed_landing_point = data["observations"][0, observed_landing_idx].astype(float)
        if stop_at_observed_landing:
            prediction_stop_idx = observed_landing_idx

    model, config, device = load_prediction_model(model_file, device=device)
    rollout_frames = config["rollout_frames"]
    input_dim = config["input_dim"]

    if prediction_stop_idx < window_size:
        raise ValueError(
            "Not enough pre-landing frames for prediction: "
            f"need {window_size}, got {prediction_stop_idx}. "
            f"Observed landing frame: {observed_landing_frame}."
        )

    windows = []
    window_start_frames = []
    window_end_frames = []
    for start in range(0, prediction_stop_idx - window_size + 1):
        end = start + window_size
        window = _adapt_feature_dim(smoothed[start:end, :6], input_dim)
        windows.append(window)
        window_start_frames.append(frames[start])
        window_end_frames.append(frames[end - 1])

    x = torch.tensor(np.asarray(windows), dtype=torch.float32, device=device)
    with torch.no_grad():
        future_traj, landing_mu, landing_log_var = model(x)

    future_traj = future_traj.detach().cpu().numpy()
    landing_mu = landing_mu.detach().cpu().numpy()
    landing_log_var = landing_log_var.detach().cpu().numpy()

    pred_npz = os.path.join(output_dir, "trajectory_predictions.npz")
    pred_csv = os.path.join(output_dir, "trajectory_predictions.csv")

    np.savez_compressed(
        pred_npz,
        future_traj=future_traj,
        landing_mu=landing_mu,
        landing_log_var=landing_log_var,
        window_start_frames=np.asarray(window_start_frames, dtype=int),
        window_end_frames=np.asarray(window_end_frames, dtype=int),
        rollout_frames=np.array([rollout_frames], dtype=int),
        input_dim=np.array([input_dim], dtype=int),
        stop_at_observed_landing=np.array([stop_at_observed_landing], dtype=bool),
        observed_landing_frame=np.array([observed_landing_frame], dtype=int),
        observed_landing_point=observed_landing_point.reshape(1, 3),
        ground_y=np.array([np.nan if ground_y is None else ground_y], dtype=float),
    )

    rows = []
    for sample_idx in range(future_traj.shape[0]):
        for step in range(future_traj.shape[1]):
            rows.append(
                {
                    "WindowIndex": sample_idx,
                    "WindowStartFrame": int(window_start_frames[sample_idx]),
                    "WindowEndFrame": int(window_end_frames[sample_idx]),
                    "Step": step + 1,
                    "Pred_X": future_traj[sample_idx, step, 0],
                    "Pred_Y": future_traj[sample_idx, step, 1],
                    "Pred_Z": future_traj[sample_idx, step, 2],
                    "Landing_X": landing_mu[sample_idx, 0],
                    "Landing_Y": landing_mu[sample_idx, 1],
                    "Landing_Z": landing_mu[sample_idx, 2],
                    "Landing_LogVar_X": landing_log_var[sample_idx, 0],
                    "Landing_LogVar_Y": landing_log_var[sample_idx, 1],
                    "Landing_LogVar_Z": landing_log_var[sample_idx, 2],
                }
            )

    import pandas as pd

    pd.DataFrame(rows).to_csv(pred_csv, index=False)
    return {
        "prediction_npz": pred_npz,
        "prediction_csv": pred_csv,
        "num_windows": int(future_traj.shape[0]),
        "rollout_frames": int(rollout_frames),
        "input_dim": int(input_dim),
        "stopped_at_observed_landing": bool(stop_at_observed_landing and observed_landing_idx is not None),
        "observed_landing_frame": observed_landing_frame,
        "observed_landing_point": observed_landing_point,
    }
