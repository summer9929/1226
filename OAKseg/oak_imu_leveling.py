"""Estimate world up in the native IMU frame from DepthAI raw IMU reports."""

from collections import deque
import math

import numpy as np


_GRAVITY_M_S2 = 9.80665
_GRAVITY_TOLERANCE_M_S2 = 1.5
_ACCEL_CORRECTION_SECONDS = 0.75
_MAX_AGE_SECONDS = 0.100
_HISTORY_SECONDS = 3.0


class ImuLeveling:
    """Match a gyro-stabilized up vector to a camera frame on the SDK host clock."""

    def __init__(self):
        self._up = None
        self._omega = None
        self._state_time = -math.inf
        self._last_accel_time = -math.inf
        self._last_gyro_time = -math.inf
        self._history = deque()

    def ingest(self, messages):
        """Consume available IMUData batches, ordered by individual report time."""
        reports = []
        for message in messages:
            for packet in message.packets:
                for is_gyro, report in ((True, packet.gyroscope), (False, packet.acceleroMeter)):
                    timestamp = report.getTimestamp().total_seconds()
                    # An IMUPacket can contain an unset report with a zero timestamp.
                    if not math.isfinite(timestamp) or timestamp <= 0:
                        continue
                    value = np.array((report.x, report.y, report.z), dtype=np.float64)
                    if np.isfinite(value).all():
                        reports.append((timestamp, is_gyro, value))

        # At equal timestamps, latch the angular velocity before correcting up.
        reports.sort(key=lambda item: (item[0], not item[1]))
        for timestamp, is_gyro, value in reports:
            previous = self._last_gyro_time if is_gyro else self._last_accel_time
            if timestamp < self._state_time or timestamp <= previous:
                continue
            self._advance_to(timestamp)
            if is_gyro:
                self._last_gyro_time = timestamp
                self._omega = value
                self._remember_up(timestamp)
            else:
                self._last_accel_time = timestamp
                if self._correct_with_acceleration(value, timestamp - previous):
                    self._remember_up(timestamp)

        while self._history and self._history[0][0] < self._state_time - _HISTORY_SECONDS:
            self._history.popleft()

    def _advance_to(self, timestamp):
        """Propagate up using the latest raw angular velocity in radians/second."""
        if ((self._up is not None and timestamp > self._history[-1][0] + _MAX_AGE_SECONDS)
                or (self._omega is not None and timestamp > self._last_gyro_time + _MAX_AGE_SECONDS)):
            # A gyro gap hides unobserved motion. Reinitialize from a valid accelerometer sample.
            self._up = None
            self._omega = None
        dt = timestamp - self._state_time
        self._state_time = timestamp
        if self._up is None or self._omega is None or dt <= 0:
            return

        speed = np.linalg.norm(self._omega)
        if speed > 0:
            axis = self._omega / speed
            sine = math.sin(speed * dt)
            cosine = math.cos(speed * dt)
            # A fixed world direction rotates opposite to body motion in body coordinates.
            self._up = (cosine * self._up - sine * np.cross(axis, self._up)
                        + (1.0 - cosine) * np.dot(axis, self._up) * axis)

    def _correct_with_acceleration(self, acceleration, dt):
        magnitude = np.linalg.norm(acceleration)
        if abs(magnitude - _GRAVITY_M_S2) > _GRAVITY_TOLERANCE_M_S2:
            return False
        # At rest, the accelerometer measures specific force and points upward.
        measured_up = acceleration / magnitude
        if self._up is None:
            self._up = measured_up
        else:
            weight = -math.expm1(-min(dt, _MAX_AGE_SECONDS) / _ACCEL_CORRECTION_SECONDS)
            corrected = (1.0 - weight) * self._up + weight * measured_up
            self._up = corrected / np.linalg.norm(corrected)
        return True

    def _remember_up(self, timestamp):
        if self._up is not None:
            if self._history and self._history[-1][0] == timestamp:
                self._history.pop()
            self._history.append((timestamp, self._up))

    def up_at(self, capture_s):
        """Return unit up for a capture within 100 ms of an estimate, or None."""
        if not math.isfinite(capture_s):
            return None
        later = None
        for earlier in reversed(self._history):
            if earlier[0] <= capture_s:
                if later is not None and later[0] <= earlier[0] + _MAX_AGE_SECONDS:
                    weight = (capture_s - earlier[0]) / (later[0] - earlier[0])
                    up = (1.0 - weight) * earlier[1] + weight * later[1]
                    norm = np.linalg.norm(up)
                    if norm > 1e-6:
                        return up / norm
                if capture_s <= earlier[0] + _MAX_AGE_SECONDS:
                    if later is None or capture_s - earlier[0] <= later[0] - capture_s:
                        return earlier[1].copy()
                break
            later = earlier
        if later is not None and later[0] <= capture_s + _MAX_AGE_SECONDS:
            return later[1].copy()
        return None
