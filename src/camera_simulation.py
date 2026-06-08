import numpy as np


class CameraFrameEKF:
    """EKF in rectified left-camera coordinates.

    State is [x, y, z, vx, vy, vz], where x is right, y is down, and z is
    forward/depth. Gravity is +Y for a level camera.
    """

    def __init__(
        self,
        dt=1 / 90,
        gravity=(0.0, 9.81, 0.0),
        k=0.025,
        process_pos_noise=5e-3,
        process_vel_noise=5e-2,
        measurement_noise=(0.04, 0.04, 0.08),
    ):
        self.dt = float(dt)
        self.gravity = np.asarray(gravity, dtype=float)
        self.k = float(k)

        self.x = np.zeros(6, dtype=float)
        self.P = np.eye(6, dtype=float)
        self.Q = np.diag(
            [
                process_pos_noise,
                process_pos_noise,
                process_pos_noise,
                process_vel_noise,
                process_vel_noise,
                process_vel_noise,
            ]
        )
        self.R = np.diag(np.square(np.asarray(measurement_noise, dtype=float)))

        self.H = np.zeros((3, 6), dtype=float)
        self.H[:3, :3] = np.eye(3)

    def set_initial_state(self, initial_state):
        self.x = np.asarray(initial_state, dtype=float).copy()
        self.P = np.diag([0.05, 0.05, 0.05, 25.0, 25.0, 25.0])

    def predict(self):
        pos = self.x[:3]
        vel = self.x[3:]
        v_norm = max(np.linalg.norm(vel), 1e-6)

        accel = -self.k * v_norm * vel + self.gravity
        self.x[:3] = pos + vel * self.dt
        self.x[3:] = vel + accel * self.dt

        v_outer = np.outer(vel, vel)
        jac_v = -self.k * (v_norm * np.eye(3) + v_outer / v_norm)
        A = np.zeros((6, 6), dtype=float)
        A[:3, 3:] = np.eye(3)
        A[3:, 3:] = jac_v
        F = np.eye(6) + A * self.dt
        self.P = F @ self.P @ F.T + self.Q

    def update(self, measurement):
        z = np.asarray(measurement, dtype=float)
        if z.shape != (3,) or np.any(~np.isfinite(z)):
            return False

        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        innovation = z - self.H @ self.x
        self.x = self.x + K @ innovation
        self.P = (np.eye(6) - K @ self.H) @ self.P
        return True
