import numpy as np


def integrate_camera_landing(
    state,
    ground_y,
    dt=1 / 240,
    gravity=(0.0, 9.81, 0.0),
    drag_k=0.025,
    max_time=5.0,
):
    """Predict landing in camera coordinates where positive Y points downward."""
    state = np.asarray(state, dtype=float).copy()
    gravity = np.asarray(gravity, dtype=float)
    if state.shape != (6,) or np.any(~np.isfinite(state)):
        return np.full(3, np.nan, dtype=float), np.nan

    t = 0.0
    prev = state.copy()
    steps = int(max_time / dt)
    for _ in range(steps):
        vel = state[3:]
        speed = max(float(np.linalg.norm(vel)), 1e-6)
        accel = -drag_k * speed * vel + gravity
        state[:3] = state[:3] + vel * dt
        state[3:] = vel + accel * dt
        t += dt

        if prev[1] < ground_y <= state[1] and state[4] > 0:
            denom = max(state[1] - prev[1], 1e-12)
            ratio = (ground_y - prev[1]) / denom
            landing = prev[:3] + ratio * (state[:3] - prev[:3])
            landing[1] = ground_y
            return landing, t - dt + ratio * dt
        prev = state.copy()

    return np.full(3, np.nan, dtype=float), np.nan
