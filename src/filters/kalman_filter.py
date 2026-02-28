import numpy as np


class KalmanFilter:
    def __init__(self, A, B, H, Q, R):
        self.A = A
        self.B = B
        self.H = H
        self.Q = Q  # process noise covariance
        self.R = R  # measurement noise covariance

        self.x = None  # state estimate
        self.P = None  # covariance estimate

    def initialize(self, x0, P0):
        self.x = x0
        self.P = P0

    def predict(self, u):
        # State prediction
        self.x = self.A @ self.x + self.B @ u

        # Covariance prediction
        self.P = self.A @ self.P @ self.A.T + self.Q

    def update(self, z):
        # Innovation
        y = z - self.H @ self.x

        # Innovation covariance
        S = self.H @ self.P @ self.H.T + self.R

        # Kalman gain
        K = self.P @ self.H.T @ np.linalg.inv(S)

        # State update
        self.x = self.x + K @ y

        # Covariance update
        I = np.eye(self.P.shape[0])
        self.P = (I - K @ self.H) @ self.P