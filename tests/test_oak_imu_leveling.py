"""Exercise timestamped leveling without a camera or DepthAI dependency."""

from datetime import timedelta
import math
from types import SimpleNamespace
import unittest

import numpy as np

from OAKseg.oak_imu_leveling import ImuLeveling


def make_report(timestamp, vector):
    x, y, z = vector
    return SimpleNamespace(x=x, y=y, z=z, getTimestamp=lambda: timedelta(seconds=timestamp))


def make_packet(accel_s=0, accel=(0, 0, 0), gyro_s=0, gyro=(0, 0, 0)):
    return SimpleNamespace(
        acceleroMeter=make_report(accel_s, accel),
        gyroscope=make_report(gyro_s, gyro),
    )


class ImuLevelingTests(unittest.TestCase):
    def test_valid_acceleration_initializes_upward_and_expires(self):
        leveling = ImuLeveling()
        leveling.ingest([SimpleNamespace(packets=[
            make_packet(accel=(0, -9.8, 0)),
            make_packet(1.0, (0, 2.0, 0)),
            make_packet(1.02, (0, math.nan, 0)),
        ])])
        self.assertIsNone(leveling.up_at(1.03))

        leveling.ingest([SimpleNamespace(packets=[make_packet(1.05, (0, -9.8, 0))])])
        np.testing.assert_allclose(leveling.up_at(1.15), (0, -1, 0))
        self.assertIsNone(leveling.up_at(1.151))
        self.assertIsNone(leveling.up_at(float('nan')))
        self.assertIsNone(leveling.up_at(0.949))

    def test_positive_body_pitch_rotates_up_in_the_opposite_direction(self):
        leveling = ImuLeveling()
        angular_velocity = (2.0, 0, 0)
        packets = [make_packet(4.0, (0, 0, 9.8), 4.0, angular_velocity)]
        for index in range(1, 51):
            t = 4.0 + index / 100
            # A large acceleration should not override the integrated gravity direction.
            packets.append(make_packet(t, (0, 0, 19.6), t, angular_velocity))
        leveling.ingest([SimpleNamespace(packets=packets)])

        np.testing.assert_allclose(leveling.up_at(4.5), (0, math.sin(1.0), math.cos(1.0)), atol=1e-10)
        np.testing.assert_allclose(leveling.up_at(4.225), (0, math.sin(0.45), math.cos(0.45)), atol=1e-10)

    def test_orders_and_deduplicates_individual_report_times(self):
        leveling = ImuLeveling()
        angular_velocity = (2.0, 0, 0)
        leveling.ingest([
            SimpleNamespace(packets=[make_packet(10.04, (0, 0, 25), 10.08, (0, 0, 0))]),
            SimpleNamespace(packets=[make_packet(10.00, (0, 0, 9.8), 10.02, angular_velocity)]),
            SimpleNamespace(packets=[make_packet(10.0, (9.8, 0, 0), 10.02, (0, 0, 0))]),
        ])
        leveling.ingest([SimpleNamespace(packets=[make_packet(10.02, (9.8, 0, 0))])])
        np.testing.assert_allclose(leveling.up_at(10.08), (0, math.sin(0.12), math.cos(0.12)), atol=1e-10)

    def test_gyro_gap_waits_for_valid_accel_and_keeps_recent_capture_history(self):
        leveling = ImuLeveling()
        initial = [make_packet(2 + index * 0.01, (0, 0, 9.8), 2 + index * 0.01) for index in range(161)]
        leveling.ingest([SimpleNamespace(packets=initial)])
        np.testing.assert_allclose(leveling.up_at(2.1), (0, 0, 1))

        leveling.ingest([SimpleNamespace(packets=[make_packet(gyro_s=3.8, gyro=(1, 0, 0))])])
        self.assertIsNone(leveling.up_at(3.8))
        leveling.ingest([SimpleNamespace(packets=[make_packet(3.82, (0, -9.8, 0))])])
        np.testing.assert_allclose(leveling.up_at(3.82), (0, -1, 0))
        np.testing.assert_allclose(leveling.up_at(3.6), (0, 0, 1))


if __name__ == '__main__':
    unittest.main()
