import numpy as np


def gaussian_noise(mean: float, std: float, size):
    return np.random.normal(mean, std, size)