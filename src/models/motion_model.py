import numpy as np


class ConstantAccelerationModel:
    """
    Discrete-time constant acceleration motion model in 2D.

    State vector:
        x = [px, py, vx, vy]

    Control input:
        u = [ax, ay]
    """

    def __init__(self, dt: float):
        self.dt = dt

        # State transition matrix
        self.A = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])

        # Control matrix
        self.B = np.array([
            [0.5 * dt**2, 0],
            [0, 0.5 * dt**2],
            [dt, 0],
            [0, dt]
        ])

    def step(self, state: np.ndarray, acceleration: np.ndarray) -> np.ndarray:
        """
        Propagate state one timestep forward.
        """
        return self.A @ state + self.B @ acceleration