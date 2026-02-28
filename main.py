import numpy as np
import matplotlib.pyplot as plt

from src.models.motion_model import ConstantAccelerationModel
from src.simulation.simulator import Simulator
from src.filters.kalman_filter import KalmanFilter
from src.sensors.accelerometer import Accelerometer
from src.sensors.gps import GPS


def acceleration_profile(t: float) -> np.ndarray:
    ax = 0.5 * np.sin(0.5 * t)
    ay = 0.3 * np.cos(0.3 * t)
    return np.array([ax, ay])


def main():

    # -----------------------------
    # Reproducibility
    # -----------------------------
    np.random.seed(42)

    dt = 0.1
    total_time = 20.0

    # -----------------------------
    # True System Simulation
    # -----------------------------
    model = ConstantAccelerationModel(dt)
    simulator = Simulator(model, total_time)

    initial_state = np.array([0.0, 0.0, 1.0, 0.0])
    states = simulator.run(initial_state, acceleration_profile)

    # -----------------------------
    # Sensors
    # -----------------------------
    acc_sensor = Accelerometer(noise_std=0.2)
    gps_sensor = GPS(noise_std=0.5, update_rate=5)

    # -----------------------------
    # Kalman Filter Setup
    # -----------------------------
    A = model.A
    B = model.B

    H = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0]
    ])

    Q = 0.01 * np.eye(4)       # Process noise
    R = 0.5**2 * np.eye(2)     # Measurement noise

    kf = KalmanFilter(A, B, H, Q, R)

    x0 = np.array([0.0, 0.0, 0.0, 0.0])
    P0 = np.eye(4)
    kf.initialize(x0, P0)

    # -----------------------------
    # Run Estimation
    # -----------------------------
    gps_measurements = []
    estimates = []

    for k in range(len(states)):

        # True acceleration
        true_acc = acceleration_profile(k * dt)

        # Measured acceleration (noisy)
        measured_acc = acc_sensor.measure(true_acc)

        # Prediction step
        kf.predict(measured_acc)

        # GPS measurement
        true_position = states[k, 0:2]
        z = gps_sensor.measure(true_position, k)

        if z is not None:
            kf.update(z)
            gps_measurements.append(z)
        else:
            gps_measurements.append([np.nan, np.nan])

        estimates.append(kf.x.copy())

    gps_measurements = np.array(gps_measurements)
    estimates = np.array(estimates)

    # -----------------------------
    # Evaluation Metrics
    # -----------------------------
    position_error = states[:, 0:2] - estimates[:, 0:2]
    position_rmse = np.sqrt(np.mean(position_error**2))

    gps_error = states[:, 0:2] - gps_measurements
    gps_rmse = np.sqrt(np.nanmean(gps_error**2))

    velocity_error = states[:, 2:4] - estimates[:, 2:4]
    velocity_rmse = np.sqrt(np.mean(velocity_error**2))

    print("GPS RMSE:", gps_rmse)
    print("Kalman Position RMSE:", position_rmse)
    print("Velocity RMSE:", velocity_rmse)
    print("Improvement (%):", 100 * (gps_rmse - position_rmse) / gps_rmse)

    # -----------------------------
    # Trajectory Plot
    # -----------------------------
    plt.figure(figsize=(8, 6))

    plt.plot(states[:, 0], states[:, 1], label="True", linewidth=2)
    plt.scatter(gps_measurements[:, 0], gps_measurements[:, 1],
                color='red', s=10, label="GPS")
    plt.plot(estimates[:, 0], estimates[:, 1],
             color='green', label="Kalman", linewidth=2)

    plt.xlabel("x position")
    plt.ylabel("y position")
    plt.legend()
    plt.title("Sensor Fusion Result")
    plt.grid(True)

    plt.savefig("trajectory_comparison.png", dpi=300)
    plt.show()

    # -----------------------------
    # Position Error Plot
    # -----------------------------
    time = np.arange(len(states)) * dt

    plt.figure()
    plt.plot(time, position_error[:, 0], label="x error")
    plt.plot(time, position_error[:, 1], label="y error")
    plt.xlabel("Time (s)")
    plt.ylabel("Position Error")
    plt.legend()
    plt.grid(True)
    plt.title("Kalman Position Error vs Time")
    plt.savefig("position_error.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    main()