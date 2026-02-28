# Physics-Based Sensor Fusion & Motion Estimation

## Overview

This project implements a physics-based sensor fusion system for 2D vehicle motion estimation using a discrete-time state-space model and a Kalman filter.

A simulated vehicle moves in 2D under time-varying acceleration. Noisy GPS and accelerometer measurements are generated, and a Kalman filter fuses these signals to estimate position and velocity.

The project demonstrates:

- State-space modeling
- Multi-rate sensor simulation
- Gaussian noise modeling
- Kalman filtering
- Quantitative error evaluation (RMSE)
- Modular Python architecture


---

## System Model

### State Vector

x_k = [p_x, p_y, v_x, v_y]

Where:
- p_x, p_y → position
- v_x, v_y → velocity


### Motion Model

Discrete-time motion model:

x_{k+1} = A x_k + B u_k

Where:
- u_k = [a_x, a_y]  (acceleration input)
- A = state transition matrix
- B = control input matrix

This follows directly from Newton’s laws:
- Acceleration updates velocity
- Velocity updates position


### Measurement Model (GPS)

z_k = H x_k + v_k

Where:
- z_k = [p_x, p_y]  (measured position)
- v_k = Gaussian measurement noise
- H extracts position from the state vector


---

## Sensors

- Accelerometer (high-rate, noisy)
- GPS (low-rate, noisy position only)
- GPS updates every 5 time steps


---

## Results

Default configuration:

- GPS RMSE: 0.503
- Kalman Position RMSE: 0.403
- Velocity RMSE: 0.294
- Improvement over raw GPS: ~19.8%

The Kalman filter reduces measurement noise and reconstructs velocity, which GPS does not directly provide.


---

## Example Output

### Trajectory Comparison

![Trajectory](trajectory_comparison.png)

### Position Error Over Time

![Position Error](position_error.png)


---

## Animation

See `sensor_fusion_animation.mp4` for a dynamic visualization of:

- True trajectory (blue)
- Noisy GPS measurements (red)
- Kalman estimate (green)


---

## Project Structure

```
physics_sensor_fusion/
│
├── main.py
├── requirements.txt
├── README.md
│
└── src/
    ├── models/
    ├── sensors/
    ├── filters/
    ├── simulation/
    └── utils/
```


---

## How to Run

Create virtual environment:

```
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Run simulation:

```
python main.py
```


---

## Applications

This architecture is relevant to:

- Autonomous vehicles
- Robotics localization
- Sensor fusion systems
- Embedded state estimation
- Control systems engineering


---

## Key Concepts Demonstrated

- Discrete-time state-space modeling
- Linear system propagation
- Gaussian noise simulation
- Kalman prediction–correction cycle
- Quantitative performance evaluation