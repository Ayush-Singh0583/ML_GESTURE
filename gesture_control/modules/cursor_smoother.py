"""
modules/cursor_smoother.py
Two cursor smoothing strategies:
  1. ExponentialSmoother  — simple, low-latency, configurable alpha
  2. KalmanSmoother       — optimal Bayesian filter, handles jitter better
                            (recommended for production use)

Both share the same interface: update(raw_x, raw_y) → (smooth_x, smooth_y)
"""

from __future__ import annotations
import numpy as np
import config


class ExponentialSmoother:
    """
    Exponential moving average:
        smooth_pos = alpha * raw_pos + (1 - alpha) * prev_smooth_pos

    Lower alpha → smoother but laggier.
    Higher alpha → faster but jitterier.
    """

    def __init__(self, alpha: float = config.CURSOR_SMOOTHING_ALPHA):
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self._smooth_x: float | None = None
        self._smooth_y: float | None = None

    def update(self, raw_x: float, raw_y: float) -> tuple[float, float]:
        if self._smooth_x is None:
            self._smooth_x, self._smooth_y = raw_x, raw_y
            return raw_x, raw_y

        self._smooth_x = self.alpha * raw_x + (1 - self.alpha) * self._smooth_x
        self._smooth_y = self.alpha * raw_y + (1 - self.alpha) * self._smooth_y
        return self._smooth_x, self._smooth_y

    def reset(self):
        self._smooth_x = self._smooth_y = None


class KalmanSmoother:
    """
    1-D Kalman filter applied independently to X and Y axes.

    State vector: [position]  (velocity is implicit via the process model)
    Measurement:  [position]

    Tuning:
        process_noise  (Q) : increase → filter trusts motion more → faster
        measure_noise  (R) : increase → filter trusts sensor less → smoother
    """

    def __init__(
        self,
        process_noise: float = config.KALMAN_PROCESS_NOISE,
        measure_noise: float = config.KALMAN_MEASURE_NOISE,
    ):
        self.Q = process_noise   # process noise covariance
        self.R = measure_noise   # measurement noise covariance

        # Independent 1-D Kalman state for X and Y
        self._x_hat = np.array([0.0])   # state estimate
        self._y_hat = np.array([0.0])
        self._Px = np.array([1.0])      # error covariance
        self._Py = np.array([1.0])
        self._initialised = False

    def update(self, raw_x: float, raw_y: float) -> tuple[float, float]:
        if not self._initialised:
            self._x_hat[0] = raw_x
            self._y_hat[0] = raw_y
            self._initialised = True
            return raw_x, raw_y

        sx = self._kalman_step(self._x_hat, self._Px, raw_x)
        sy = self._kalman_step(self._y_hat, self._Py, raw_y)
        self._x_hat[0], self._Px[0] = sx
        self._y_hat[0], self._Py[0] = sy
        return float(self._x_hat[0]), float(self._y_hat[0])

    def _kalman_step(
        self, x_hat: np.ndarray, P: np.ndarray, measurement: float
    ) -> tuple[float, float]:
        # Predict
        x_pred = x_hat[0]          # constant-position model (no velocity)
        P_pred = P[0] + self.Q

        # Update (Kalman gain)
        K = P_pred / (P_pred + self.R)
        x_new = x_pred + K * (measurement - x_pred)
        P_new = (1 - K) * P_pred
        return x_new, P_new

    def reset(self):
        self._initialised = False
        self._Px = np.array([1.0])
        self._Py = np.array([1.0])


class CursorMapper:
    """
    Maps normalised hand coordinates [0,1] to screen pixel coordinates.
    Applies dead-zone and margin clamping.

    Usage:
        mapper = CursorMapper(screen_w=1920, screen_h=1080)
        screen_x, screen_y = mapper.map(norm_x, norm_y)
    """

    def __init__(self, screen_w: int, screen_h: int):
        self.screen_w = screen_w
        self.screen_h = screen_h
        self._prev_norm = None

        # Use Kalman by default; swap with ExponentialSmoother if preferred
        self._smoother = KalmanSmoother()

    def map(self, norm_x: float, norm_y: float) -> tuple[int, int]:
        """
        Map normalised [0,1] frame coords to screen pixels with smoothing.
        """
        # Dead zone: ignore tiny movements
        if self._prev_norm is not None:
            dx = abs(norm_x - self._prev_norm[0])
            dy = abs(norm_y - self._prev_norm[1])
            if dx < config.CURSOR_DEAD_ZONE and dy < config.CURSOR_DEAD_ZONE:
                norm_x, norm_y = self._prev_norm

        self._prev_norm = (norm_x, norm_y)

        # Smooth
        sx, sy = self._smoother.update(norm_x, norm_y)

        # Margin: keep cursor inside safe screen area
        m = config.SCREEN_MARGIN_FRAC
        sx = np.clip(sx, m, 1 - m)
        sy = np.clip(sy, m, 1 - m)

        # Remap [m, 1-m] → [0, screen_dim]
        screen_x = int((sx - m) / (1 - 2 * m) * self.screen_w)
        screen_y = int((sy - m) / (1 - 2 * m) * self.screen_h)

        screen_x = int(np.clip(screen_x, 0, self.screen_w - 1))
        screen_y = int(np.clip(screen_y, 0, self.screen_h - 1))

        return screen_x, screen_y

    def reset(self):
        self._smoother.reset()
        self._prev_norm = None
