import numpy as np


class Simulator:
    """
    Runs time evolution of the motion model.
    """

    def __init__(self, model, total_time: float):
        self.model = model
        self.total_time = total_time
        self.steps = int(total_time / model.dt)

    def run(self, initial_state: np.ndarray, acceleration_function):
        """
        Simulate trajectory.
        """
        states = []
        state = initial_state.copy()

        for k in range(self.steps):
            t = k * self.model.dt
            acc = acceleration_function(t)

            state = self.model.step(state, acc)
            states.append(state)

        return np.array(states)