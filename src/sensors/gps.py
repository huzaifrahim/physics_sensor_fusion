import numpy as np
from src.utils.noise import gaussian_noise


class GPS:
    def __init__(self, noise_std: float, update_rate: int):
        self.noise_std = noise_std
        self.update_rate = update_rate

    def measure(self, true_position: np.ndarray, step: int):
        if step % self.update_rate == 0:
            noise = gaussian_noise(0.0, self.noise_std, size=2)
            return true_position + noise
        else:
            return None