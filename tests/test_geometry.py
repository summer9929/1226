"""用已知位置的合成点验证 RGB-D 几何运算，距离和高度的期望值均为米。"""

import unittest

import numpy as np

from OAKseg.geometry import (
    camera_to_vehicle, leveled_camera_to_vehicle, pixels_to_camera,
)


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.K = np.array([[400., 0., 320.], [0., 200., 100.], [0., 0., 1.]])

    def test_principal_left_and_right_rays(self):
        # 同一平面上的三个像素分别位于主点、画面左侧和右侧。
        depth = np.full(3, 2000, dtype=np.uint16)
        camera = pixels_to_camera([320, 220, 420], [100, 100, 100], depth, self.K)
        np.testing.assert_allclose(camera, [[0, 0, 2], [-0.5, 0, 2], [0.5, 0, 2]])
        vehicle = camera_to_vehicle(camera)
        np.testing.assert_allclose(vehicle, [[2, 0, 0], [2, 0.5, 0], [2, -0.5, 0]])
        np.testing.assert_array_equal(depth, [2000, 2000, 2000])

    def test_reprojection_with_skew_and_subpixel_coordinates(self):
        self.K[0, 1] = 12.
        camera = np.array([[0.275, -0.3, 1.5], [0.5, 0.25, 2.5]])
        homogeneous = camera @ self.K.T
        uv = homogeneous[:, :2] / homogeneous[:, 2:3]
        recovered = pixels_to_camera(uv[:, 0], uv[:, 1], camera[:, 2] * 1000, self.K)
        np.testing.assert_allclose(recovered, camera, rtol=1e-5, atol=1e-6)

    def test_custom_rigid_transform(self):
        rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        points = np.array([[1., 2., 3.], [0., 0., 0.]])
        expected = [[-1.6, 0.8, 4.5], [0.4, -0.2, 1.5]]
        translated = camera_to_vehicle(points, R=rotation, t=[0.4, -0.2, 1.5])
        np.testing.assert_allclose(translated, expected, rtol=1e-6)
        np.testing.assert_array_equal(points, [[1., 2., 3.], [0., 0., 0.]])

    def test_level_gravity_direction_matches_default_rotation(self):
        for magnitude in (9.81, 1e-20, 1e20):
            with self.subTest(magnitude=magnitude):
                rotation = leveled_camera_to_vehicle([0., -magnitude, 0.])
                np.testing.assert_array_equal(camera_to_vehicle(np.eye(3), R=rotation),
                                              camera_to_vehicle(np.eye(3)))

    def test_tilted_gravity_direction_restores_ground_plane(self):
        up = np.array([1., -3., -2.])
        up /= np.linalg.norm(up)
        optical_forward = np.array([0., 0., 1.])
        forward = optical_forward - up[2] * up
        forward /= np.linalg.norm(forward)
        rotation = leveled_camera_to_vehicle(up * 9.81)

        np.testing.assert_allclose(rotation @ up, [0., 0., 1.], atol=1e-6)
        np.testing.assert_allclose(rotation[0], forward, atol=1e-6)
        np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-6)
        self.assertAlmostEqual(np.linalg.det(rotation), 1.0, places=6)

        ground = 2.0 * forward - 1.5 * up
        vehicle = camera_to_vehicle([ground, ground + 0.25 * up], R=rotation)
        np.testing.assert_allclose(vehicle[:, 0], [2.0, 2.0], atol=1e-6)
        np.testing.assert_allclose(vehicle[:, 2], [-1.5, -1.25], atol=1e-6)

    def test_invalid_or_vertical_gravity_direction(self):
        for up in ([0., 0.], [[0., -1., 0.]], [0., np.inf, 0.], [0., 0., 0.],
                   [0., 0., 1.], [1e-5, 0., -1.]):
            with self.subTest(up=up), self.assertRaises(ValueError):
                leveled_camera_to_vehicle(up)

    def test_ground_referenced_vehicle_origin(self):
        # 车辆原点移到地面，光心在车辆坐标系中的 Z 为 1.5 m。
        points = np.array([[0., 1.5, 2.], [0., 1.25, 2.]])
        vehicle = camera_to_vehicle(points, t=[0., 0., 1.5])
        np.testing.assert_allclose(vehicle[:, 2], [0., 0.25])

    def test_empty_batch_preserves_shapes(self):
        uv = np.empty(0, dtype=np.int32)
        depth = np.empty(0, dtype=np.uint16)
        camera = pixels_to_camera(uv, uv, depth, self.K)
        self.assertEqual(camera.shape, (0, 3))
        vehicle = camera_to_vehicle(camera)
        self.assertEqual(vehicle.shape, (0, 3))

    def test_invalid_pixel_batches_and_depth(self):
        bad_batches = (
            ([320, 321], [100], [1000, 1000]),
            ([320], [100], [1000, 1000]),
            ([[320, 321]], [[100, 101]], [[1000, 1000]]),
            ([np.nan], [100], [1500]), ([320], [np.inf], [1500]),
            ([320], [100], [np.nan]), ([320], [100], [-1]),
            ([320], [100], np.array([0], dtype=np.uint16)),
            ([320], [100], np.array([65535], dtype=np.uint16)),
        )
        for u, v, depth in bad_batches:
            with self.subTest(u=u, v=v, depth=depth), self.assertRaises(ValueError):
                pixels_to_camera(u, v, depth, self.K)

    def test_invalid_intrinsics(self):
        for bad_k in (np.eye(2), np.diag([0, 200, 1]), np.diag([400, -200, 1]),
                      np.diag([400, np.inf, 1]), np.diag([400, 200, 0])):
            with self.subTest(K=bad_k), self.assertRaises(ValueError):
                pixels_to_camera([320], [100], [1500], bad_k)

    def test_invalid_rotation_translation_and_point_arrays(self):
        points = np.array([[1., 2., 3.]])
        for bad_r in (np.eye(2), np.diag([2, 1, 1]), np.diag([-1, 1, 1]),
                      np.diag([np.nan, 1, 1])):
            with self.subTest(R=bad_r), self.assertRaises(ValueError):
                camera_to_vehicle(points, R=bad_r)
        for bad_t in ([1, 2], [0, np.inf, 0]):
            with self.subTest(t=bad_t), self.assertRaises(ValueError):
                camera_to_vehicle(points, t=bad_t)
        for bad_points in (np.ones((3, 2)), np.array([[1, np.nan, 2]])):
            with self.subTest(points=bad_points):
                with self.assertRaises(ValueError):
                    camera_to_vehicle(bad_points)


if __name__ == '__main__':
    unittest.main()
