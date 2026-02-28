import numpy as np
from src.utils.noise import gaussian_noise


class Accelerometer:
    def __init__(self, noise_std: float):
        self.noise_std = noise_std

    def measure(self, true_acceleration: np.ndarray):
        noise = gaussian_noise(0.0, self.noise_std, size=2)
        return true_acceleration + noise