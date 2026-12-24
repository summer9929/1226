"""合成帧验证相机安装外参、像素观测及车体空间边界。"""

from dataclasses import asdict, replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import OAKseg.local_space_perception as perception
from OAKseg.local_space_perception import (
    CameraExtrinsics, CorridorConfig, DepthRange, LocalSpaceConfig, NonpassableConfig, SpatialROI,
    _corridor_interval, extract_driving_corridor, load_extrinsics, measure_nearest_nonpassable,
    perceive_local_space, project_pixels,
)


def installation_config():
    return dict(R_vc=[[0, 0, 1], [-1, 0, 0], [0, -1, 0]], t_vc_m=[0., 0., .8],
                camera_frame='physical_rgb', vehicle_reference_origin='test origin',
                camera_installation='test mount', calibration_status='nominal_unverified')


class InstallationTests(unittest.TestCase):
    def test_current_and_legacy_json(self):
        config = installation_config()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'mount.json'
            path.write_text(json.dumps(dict(config, translation_unit='m')), encoding='utf-8')
            mount = load_extrinsics(path)
            del config['camera_frame']
            path.write_text(json.dumps(config), encoding='utf-8')
            old = load_extrinsics(path)
        np.testing.assert_equal(mount.t_vc_m, old.t_vc_m)
        self.assertEqual(old.camera_frame, 'physical_rgb')
        self.assertFalse(mount.calibrated)

    def test_invalid_config(self):
        config = installation_config()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'mount.json'
            for changes in ({'R_vc': None}, {'R_vc': np.diag([1, 1, -1]).tolist()},
                            {'R_vc': (2 * np.eye(3)).tolist()}, {'t_vc_m': [0, 0]},
                            {'t_vc_m': [0, 0, float('nan')]}, {'translation_unit': 'mm'},
                            {'camera_frame': 'unknown'}, {'calibration_status': 'yes'}):
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    path.write_text(json.dumps({**config, **changes}), encoding='utf-8')
                    load_extrinsics(path)

    def test_frame_rotation_translation_composition(self):
        mount = replace(CameraExtrinsics(**installation_config()), t_vc_m=[1., 2., 0.8])
        transform = np.array([[0, -1, 0, .1], [1, 0, 0, .2], [0, 0, 1, .3], [0, 0, 0, 1]])
        frame = mount.for_rectified_rgb(transform)
        np.testing.assert_allclose(frame.R_vc @ [1, 2, 3] + frame.t_vc_m, [4.3, 3.9, -.4])
        self.assertIs(frame.for_rectified_rgb(), frame)
        with self.assertRaises(ValueError):
            mount.for_rectified_rgb()
        with self.assertRaises(ValueError):
            frame.for_rectified_rgb(transform)

    def test_depthai_rgb_metadata_in_meters(self):
        try:
            import depthai as dai
        except ImportError:
            self.skipTest('需要 DepthAI v3')
        if not dai.__version__.startswith('3.'):
            self.skipTest('需要 DepthAI v3')
        from oakdseg1 import measurement_extrinsics
        mount = replace(CameraExtrinsics(**installation_config()), t_vc_m=[1., 2., .8])
        frame = dai.ImgFrame()
        ext = dai.Extrinsics(np.eye(3).tolist(), dai.Point3f(10, 20, 30),
                             dai.CameraBoardSocket.CAM_A, dai.LengthUnit.MILLIMETER)
        frame.setTransformation(dai.ImgTransformation(
            4, 3, np.eye(3).tolist(), dai.CameraModel.Perspective, [0.] * 14, ext))
        result = measurement_extrinsics(dai, frame, mount)
        np.testing.assert_allclose(result.t_vc_m, [1.03, 1.99, .78])


class PixelTests(unittest.TestCase):
    def setUp(self):
        self.mount = replace(CameraExtrinsics(**installation_config()), camera_frame='rectified_rgb',
                             t_vc_m=[1, 2, .8])
        self.K = np.array([[2., .5, 1.], [0., 2., 0.], [0., 0., 1.]])
        self.mask = np.array([[0, 1, 0], [1, 0, 1]], dtype=np.uint8)
        self.depth = np.array([[1001, 0, 65535], [500, 2000, 1500]], dtype=np.uint16)

    def test_observed_and_unknown_for_both_labels(self):
        mask_before = self.mask.copy()
        result = project_pixels(self.mask, self.depth, self.K, self.mount,
                                [2, 0, 1, 1, 2, 0], [1, 0, 0, 1, 0, 1], DepthRange(1.001, 1.5))
        np.testing.assert_equal(result.labels, [1, 0, 1, 0, 0, 1])
        np.testing.assert_equal(result.valid_depth, [True, True, False, False, False, False])
        np.testing.assert_allclose(result.camera_xyz_m[0], [.5625, .75, 1.5])
        np.testing.assert_allclose(result.vehicle_xyz_m[0], [2.5, 1.4375, .05], atol=1e-7)
        self.assertTrue(np.isnan(result.vehicle_xyz_m[2:]).all())
        self.assertTrue(np.isnan(result.camera_xyz_m[2:]).all())
        self.assertEqual(result.calibration_status, self.mount.calibration_status)
        np.testing.assert_equal(self.mask, mask_before)

    def test_invalid_grid_pixel_and_frame(self):
        for mask, depth, mount, u, v in (
            (self.mask, self.depth.T, self.mount, [0], [0]),
            (self.mask, self.depth.astype(float), self.mount, [0], [0]),
            (self.mask.astype(bool), self.depth, self.mount, [0], [0]),
            (self.mask + 2, self.depth, self.mount, [0], [0]),
            (self.mask, self.depth, self.mount, [-1], [0]),
            (self.mask, self.depth, self.mount, [3], [0]),
            (self.mask, self.depth, self.mount, [.2], [0]),
            (self.mask, self.depth, replace(self.mount, camera_frame='physical_rgb'), [0], [0]),
        ):
            with self.subTest(u=u, v=v), self.assertRaises(ValueError):
                project_pixels(mask, depth, self.K, mount, u, v)

    def test_depth_limits(self):
        depth = np.array([0, 1, 65534, 65535], dtype=np.uint16)
        np.testing.assert_equal(DepthRange().valid(depth), [False, True, True, False])
        for low, high in [(0, 1), (.2, .2), (4, 1), (1, np.inf), (np.nan, 4), ('1', 2)]:
            with self.subTest(low=low, high=high), self.assertRaises(ValueError):
                DepthRange(low, high)

    def test_integer_filter_preserves_meter_range_edges(self):
        depth = np.arange(65536, dtype=np.uint16)
        meters = depth / 1000.
        for low, high in (
            (np.nextafter(.009, np.inf), np.nextafter(1.001, -np.inf)),
            (1.001, 1.009),
            (1.0015, 1.0016),  # 两个界限之间没有任何整数毫米读数。
            (0.0001, 0.0009),
        ):
            with self.subTest(low=low, high=high):
                np.testing.assert_array_equal(DepthRange(low, high).valid(depth),
                                              (meters >= low) & (meters <= high))


class RegionTests(unittest.TestCase):
    def test_translated_vehicle_boundaries_and_unknown(self):
        # Xv = Zc - 1，Yv = -Xc。不同行的巨大垂向差值不能影响归属。
        mount = replace(CameraExtrinsics(**installation_config()), camera_frame='rectified_rgb',
                        t_vc_m=[-1., 0., .8])
        K = [[4., 0., 3.], [0., .01, 0.], [0., 0., 1.]]
        depth = np.array([[2000, 2000, 2000, 1000, 6000, 0, 2000],
                          [2000, 2000, 2000, 6000, 6001, 1500, 3000]], dtype=np.uint16)
        mask = np.ones_like(depth, dtype=np.uint8)
        v, u = np.indices(depth.shape)
        result = project_pixels(mask, depth, K, mount, u.ravel(), v.ravel())
        membership = SpatialROI(1.5, .25, roi_x_min_m=.5, roi_x_max_m=5., roi_width_m=3.).classify(result)
        np.testing.assert_equal(membership.roi.reshape(depth.shape),
                                [[1, 1, 1, 0, 1, -1, 1], [1, 1, 1, 1, 0, 1, 0]])
        np.testing.assert_equal(membership.corridor.reshape(depth.shape),
                                [[0, 1, 1, 0, 0, -1, 0], [0, 1, 1, 1, 0, 1, 0]])
        self.assertLess(result.vehicle_xyz_m[10, 2], -500)

    def test_width_validation(self):
        self.assertEqual(SpatialROI(2., .5).corridor_width_m, 3.)
        self.assertAlmostEqual(SpatialROI(.8, .2, roi_width_m=1.2).corridor_width_m, 1.2)
        for args in [(2., .51, 0., 10., 3.), (0., .2), (1., -.1), (1., np.nan)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                SpatialROI(*args)

    def test_default_roi_and_corridor_include_edges_at_any_height(self):
        roi = SpatialROI(1.5, .25)
        self.assertEqual(roi.corridor_y_bounds_m, (-1., 1.))
        points = np.array([
            [0., 1., -100.], [10., -1., 100.], [5., -3., 0.], [5., 3., 1.],
            [-.01, 0., 0.], [10.01, 0., 0.], [5., -3.01, 0.],
        ])
        inside, corridor = roi.contains_vehicle_points(points)
        np.testing.assert_array_equal(inside, [1, 1, 1, 1, 0, 0, 0])
        np.testing.assert_array_equal(corridor, [1, 1, 0, 0, 0, 0, 0])

    def test_extract_driving_corridor_keeps_fields_and_counts_both_classes(self):
        roi = SpatialROI(1.5, .25, roi_x_min_m=2., roi_x_max_m=4., roi_width_m=4.)
        mount = replace(CameraExtrinsics(**installation_config()), camera_frame='rectified_rgb')
        K = [[2., 0., 3.], [0., 2., 0.], [0., 0., 1.]]
        depth = np.array([[2000, 2000, 2000, 4000, 2000, 2000, 2000],
                          [0, 0, 1999, 4001, 2000, 65535, 0]], dtype=np.uint16)
        mask = np.array([[1, 0, 1, 0, 1, 0, 1],
                         [0, 1, 1, 1, 0, 0, 0]], dtype=np.uint8)
        v, u = np.indices(depth.shape)
        observations = project_pixels(mask, depth, K, mount, u.ravel(), v.ravel())
        result = extract_driving_corridor(observations, roi)

        selected = [2, 3, 4, 11]
        for name in ('u', 'v', 'labels', 'depth_mm', 'valid_depth', 'camera_xyz_m', 'vehicle_xyz_m'):
            np.testing.assert_array_equal(getattr(result.points, name), getattr(observations, name)[selected])
        self.assertEqual(result.points.calibration_status, observations.calibration_status)
        self.assertEqual((result.valid_point_count, result.passable_point_count,
                          result.candidate_nonpassable_point_count), (4, 2, 2))
        self.assertLess(result.points.vehicle_xyz_m[-1, 2], 0.)

        empty = extract_driving_corridor(observations, replace(roi, roi_x_min_m=6., roi_x_max_m=8.))
        self.assertEqual(empty.points.vehicle_xyz_m.shape, (0, 3))
        self.assertEqual((empty.valid_point_count, empty.passable_point_count,
                          empty.candidate_nonpassable_point_count), (0, 0, 0))


class CorridorLengthTests(unittest.TestCase):
    def setUp(self):
        self.roi = SpatialROI(.4, 0.)
        self.config = CorridorConfig()

    def measure(self, samples, *, blocked_x=(None, None), gap=.1):
        start, end, status = _corridor_interval(
            [np.asarray(samples, dtype=np.float32)], blocked_x, self.config.band_edges(self.roi), gap,
        )
        return (end - start if start is not None else None), status

    def test_even_equal_width_bands(self):
        default_edges = self.config.band_edges(SpatialROI(1.5, .25))
        self.assertEqual(default_edges.size, 11)
        np.testing.assert_allclose(default_edges[[0, -1]], [-1., 1.])
        np.testing.assert_allclose(np.diff(default_edges), .2, atol=1e-7)
        other_edges = self.config.band_edges(SpatialROI(1.41, .25))
        self.assertEqual(other_edges.size, 11)
        np.testing.assert_allclose(np.diff(other_edges), .191, atol=1e-7)

    def test_shared_interval_uses_inclusive_edges_and_sorted_observations(self):
        # 两条外边界和共享的 Yv=0 均有观测，输入顺序与纵向顺序不同。
        samples = [(1.18, .2), (1., -.2), (1.1, -.2), (1.2, -.2), (1.08, 0.), (1.2, .2)]
        length, status = self.measure(samples)
        self.assertEqual(status, 'measured')
        self.assertAlmostEqual(length, .12, places=6)

    def test_first_break_and_configurable_observation_gap(self):
        samples = [(1., -.1), (1.1, -.1), (1.21, -.1), (1.3, -.1),
                   (1.05, .1), (1.12, .1), (1.21, .1), (1.3, .1)]
        self.assertAlmostEqual(self.measure(samples)[0], .05, places=6)
        self.assertAlmostEqual(self.measure(samples, gap=.12)[0], .25, places=6)

    def test_quantized_coordinates_keep_exact_maximum_gap(self):
        samples = [(.914, -.1), (1.014, -.1), (1.115, -.1),
                   (.95, .1), (1., .1), (1.05, .1), (1.1, .1), (1.15, .1)]
        self.assertAlmostEqual(self.measure(samples)[0], .064, places=6)

    def test_reliable_nonpassable_takes_precedence_at_identical_forward_position(self):
        samples = [(x, y) for x in (1., 1.05, 1.1, 1.15, 1.2) for y in (-.1, .1)]
        self.assertAlmostEqual(self.measure(samples, blocked_x=(1.15, None))[0], .10, places=6)
        self.assertEqual(self.measure(samples, blocked_x=(1., None)), (None, 'insufficient_band_support'))

    def test_missing_short_and_disjoint_bands(self):
        for samples, expected in (
            ([(1., -.1), (1.05, -.1)], 'insufficient_band_support'),
            ([(1., -.1), (1., -.1), (1., .1), (1.05, .1)], 'insufficient_band_support'),
            ([(1., -.1), (1.25, -.1), (1.3, -.1), (1., .1), (1.05, .1)], 'insufficient_band_support'),
            ([(1., -.1), (1.05, -.1), (1.1, .1), (1.15, .1)], 'no_common_interval'),
        ):
            with self.subTest(samples=samples):
                self.assertEqual(self.measure(samples), (None, expected))


class NearestNonpassableTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.ones((64, 192), dtype=np.uint8)
        self.depth = np.full(self.mask.shape, 1500, dtype=np.uint16)
        self.K = np.array([[120., 3., 96.], [0., 200., 32.], [0., 0., 1.]])
        self.ext = replace(CameraExtrinsics(**installation_config()), camera_frame='rectified_rgb',
                           t_vc_m=[.25, .1, .8])
        self.roi = SpatialROI(1.5, .25)

    def measure(self, **kwargs):
        return measure_nearest_nonpassable(
            self.mask, self.depth, self.K, self.ext, self.roi, enable_debug_statistics=True, **kwargs,
        )

    def assert_unmeasured(self, result, reason):
        self.assertEqual(result.nonpassable_measurement_status, reason)
        self.assertEqual(result.debug_statistics.valid_candidate_count, 0)
        self.assertIsNone(result.nearest_forward_min_m)
        self.assertIsNone(result.nearest_nonpassable_pixel)
        json.dumps(asdict(result), allow_nan=False)

    def test_nearest_point_uses_forward_position_across_bands(self):
        # 车辆前向最近点偏离光轴，光心距最小的是另一个点。
        u, v = 156, 42
        self.depth[v-4:v+5, u-4:u+5] = 1000
        self.mask[v, u] = 0
        self.depth[25:38, 90:103] = 1040
        self.mask[32, 96] = 0
        result = self.measure(config=NonpassableConfig(min_nonpassable_support=0))
        self.assertEqual(result.nearest_nonpassable_pixel, (u, v))
        self.assertEqual(result.nonpassable_measurement_status, 'measured')
        self.assertAlmostEqual(result.nearest_forward_min_m, 1.25, places=6)
        json.dumps(asdict(result), allow_nan=False)

    def test_yawed_camera_selects_vehicle_x_not_nearest_optical_depth(self):
        angle = np.deg2rad(20.)
        c, s = np.cos(angle), np.sin(angle)
        yaw = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        self.ext = replace(self.ext, R_vc=yaw @ self.ext.R_vc)
        self.depth[26:39, 43:56] = 1100
        self.mask[32, 49] = 0
        self.depth[26:39, 133:146] = 1000
        self.mask[32, 139] = 0
        result = self.measure(config=NonpassableConfig(min_nonpassable_support=0))
        self.assertEqual(result.nearest_nonpassable_pixel, (49, 32))
        x_camera = (49 - 96) * 1.1 / 120
        self.assertAlmostEqual(result.nearest_forward_min_m, .25 + c * 1.1 + s * x_camera, places=6)

    def test_equal_minima_choose_row_major_first(self):
        for u, v in [(100, 25), (90, 26), (99, 25)]:
            self.mask[v, u] = 0
        result = self.measure(config=NonpassableConfig(min_nonpassable_support=0))
        self.assertEqual(result.nearest_nonpassable_pixel, (99, 25))
        self.assertAlmostEqual(result.nearest_forward_min_m, 1.75, places=6)

    def test_nearest_points_and_debug_counts_across_row_batches(self):
        self.mask = np.ones((70, 1024), np.uint8)
        self.depth = np.zeros_like(self.mask, dtype=np.uint16)
        self.K[0, 2] = 512.
        # 三组候选横跨三批；第二、三组仅在上一批的末行附近有深度支持。
        for u, v, z in [(500, 12, 1500), (520, 32, 1000), (510, 66, 1800)]:
            self.mask[v, u] = 0
            self.depth[v, u] = z
            self.depth[v - 3, [u - 3, u, u + 3]] = z
        result = self.measure(config=NonpassableConfig(min_nonpassable_support=0))
        self.assertEqual(result.debug_statistics.valid_candidate_count, 3)
        self.assertEqual(result.nearest_nonpassable_pixel, (520, 32))
        self.assertAlmostEqual(result.nearest_forward_min_m, 1.25)
        self.assertAlmostEqual(result.debug_statistics.full_frame_valid_depth_ratio, 12 / self.depth.size)

    def test_nearer_pixels_outside_roi_and_corridor_are_excluded(self):
        self.roi = SpatialROI(.30, 0., roi_width_m=1.)
        # 0.9 m 的光轴深度在整体横向 ROI 外；1.1 m 位于 ROI 内、走廊外。
        self.mask[10:22, 4:16] = 0
        self.depth[5:27, :21] = 900
        self.mask[16:28, 69:81] = 0
        self.depth[11:33, 64:86] = 1100
        self.mask[35:47, 98:110] = 0
        result = self.measure()
        self.assertAlmostEqual(result.nearest_forward_min_m, 1.75)
        self.assertTrue(98 <= result.nearest_nonpassable_pixel[0] < 110)

    def test_small_supported_near_patch_survives_with_a_large_far_patch(self):
        self.depth[8:22, 53:67] = 950
        self.mask[12:17, 57:62] = 0
        self.mask[21:52, 95:126] = 0
        result = self.measure()
        self.assertAlmostEqual(result.nearest_forward_min_m, 1.20, places=6)
        u, v = result.nearest_nonpassable_pixel
        self.assertTrue(57 <= u < 62 and 12 <= v < 17)

    def test_isolated_depth_is_rejected_from_supported_surface(self):
        self.mask[18:44, 81:107] = 0
        self.depth[30, 96] = 800
        result = self.measure()
        self.assertAlmostEqual(result.nearest_forward_min_m, 1.75)
        self.assertGreaterEqual(result.debug_statistics.rejected_candidate_count, 1)
        self.assertEqual(result.debug_statistics.corridor_candidate_count, 26 * 26)

    def test_two_by_two_replicated_depth_cannot_supply_independent_support(self):
        self.mask[30:32, 90:92] = 0
        self.depth[30:32, 90:92] = 800
        result = self.measure()
        self.assert_unmeasured(result, 'insufficient_support')
        self.assertEqual(result.debug_statistics.rejected_candidate_count, 4)

    def test_small_semantic_patch_can_use_nearby_surface_depth_support(self):
        self.mask[30:32, 90:92] = 0
        result = self.measure()
        self.assertEqual(result.debug_statistics.valid_candidate_count, 4)
        self.assertEqual(result.nearest_nonpassable_pixel, (90, 30))

    def test_support_uses_axial_depth_error_and_actual_spatial_radius(self):
        self.mask[32, 96] = 0
        config = NonpassableConfig(min_nonpassable_support=0, depth_consistency_threshold_m=.025,
                                   depth_noise_m_per_m2=.002, max_neighbor_distance_m=.1)
        self.depth.fill(1040)
        self.depth[32, 96] = 1000
        self.assert_unmeasured(self.measure(config=config), 'insufficient_support')
        self.depth.fill(3040)
        self.depth[32, 96] = 3000
        self.assertEqual(self.measure(config=config).nearest_nonpassable_pixel, (96, 32))
        self.K[0, 0] = self.K[1, 1] = 40
        self.depth.fill(1500)
        self.assert_unmeasured(self.measure(config=config), 'insufficient_support')

    def test_image_border_neighborhood_cannot_wrap_to_opposite_edges(self):
        self.mask[0, 0] = 0
        self.depth.fill(0)
        self.depth[0, 0] = 600
        # 图像的右边和下边即使存在同深度观测，也不能支持左上角候选点。
        self.depth[-3:, :] = self.depth[:, -3:] = 600
        config = NonpassableConfig(min_nonpassable_support=0)
        self.assert_unmeasured(self.measure(config=config), 'insufficient_support')

    def test_no_candidates_is_distinct_from_invalid_candidate_depth(self):
        self.assert_unmeasured(self.measure(), 'no_nonpassable')
        self.mask[20:25, 85:90] = 0
        self.depth[20:25, 85:90] = 65535
        self.assert_unmeasured(self.measure(), 'invalid_depth')
        self.depth.fill(0)
        self.assert_unmeasured(self.measure(), 'invalid_depth')
        self.depth.fill(1500)
        self.assert_unmeasured(self.measure(depth_range=DepthRange(.2, 1.4)), 'invalid_depth')

    def test_empty_roi_and_empty_corridor_have_distinct_reasons(self):
        self.mask[25:45, 50:70] = 0
        self.roi = SpatialROI(.3, 0., roi_x_max_m=1.7)
        self.assert_unmeasured(self.measure(), 'outside_roi')
        self.roi = SpatialROI(.3, 0., roi_x_max_m=5)
        self.assert_unmeasured(self.measure(), 'outside_corridor')


class SingleFramePerceptionTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.ones((32, 49), dtype=np.uint8)
        self.depth = np.broadcast_to(1000 + 5 * np.arange(31, -1, -1)[:, None],
                                     self.mask.shape).astype(np.uint16)
        self.K = [[250., 0., 24.], [0., 250., 16.], [0., 0., 1.]]
        self.ext = replace(CameraExtrinsics(**installation_config()), camera_frame='rectified_rgb',
                           t_vc_m=[.25, 0., .8])
        self.config = LocalSpaceConfig(roi=SpatialROI(.4, 0.))

    def measure(self):
        return perceive_local_space(self.depth, self.mask, self.K, self.config, extrinsics=self.ext)

    def test_same_frame_length_and_nearest_result_with_strict_json(self):
        self.mask[20:22, 38:40] = 0
        self.mask.setflags(write=False)
        self.depth.setflags(write=False)
        result = self.measure()
        data = json.loads(result.to_json())
        self.assertEqual(data, json.loads(json.dumps(result.to_dict(), allow_nan=False)))
        self.assertEqual(data['corridor_measurement_status'], 'measured')
        self.assertAlmostEqual(data['corridor_start_m'], 1.25, places=6)
        self.assertAlmostEqual(data['corridor_end_m'], 1.295, places=6)
        self.assertAlmostEqual(data['corridor_passable_length_m'], .045, places=6)
        self.assertEqual(data['nonpassable_measurement_status'], 'measured')
        self.assertEqual(data['nearest_nonpassable_pixel'], [38, 21])
        self.assertAlmostEqual(data['nearest_forward_min_m'], 1.30, places=6)
        self.assertEqual(data['warning_state'], 'STOP_REQUEST')
        self.assertNotIn('debug_statistics', data)
        self.assertIs(data['extrinsics_calibrated'], False)
        self.assertGreaterEqual(data['processing_ms'], data['corridor_measurement_ms']
                                + data['nonpassable_processing_ms'])

    def test_valid_and_missing_outputs_are_independent_across_calls(self):
        open_corridor = self.measure()
        self.assertAlmostEqual(open_corridor.corridor.length_m, .155, places=6)
        self.assertEqual(open_corridor.nonpassable.nonpassable_measurement_status, 'no_nonpassable')
        self.assertIsNone(open_corridor.nonpassable.nearest_forward_min_m)
        self.assertEqual(open_corridor.warning_state, 'UNKNOWN')

        self.mask.fill(0)
        blocked = self.measure()
        self.assertIsNone(blocked.corridor.length_m)
        self.assertAlmostEqual(blocked.nonpassable.nearest_forward_min_m, 1.25)

        self.depth.fill(65535)
        missing = json.loads(self.measure().to_json())
        self.assertEqual(missing['nonpassable_measurement_status'], 'invalid_depth')
        self.assertEqual(missing['warning_state'], 'UNKNOWN')
        self.assertIsNone(missing['corridor_passable_length_m'])
        self.assertIsNone(missing['nearest_forward_min_m'])
        self.assertAlmostEqual(open_corridor.corridor.length_m, .155, places=6)

    def test_shared_range_roi_and_calibration(self):
        self.config = LocalSpaceConfig(SpatialROI(.4, 0., roi_x_max_m=1.30),
                                       depth_range=DepthRange(1.020, 1.100), enable_debug_statistics=True)
        self.ext = replace(self.ext, calibration_status='calibrated')
        self.mask[12:14, 38:40] = 0
        data = self.measure().to_dict()
        self.assertAlmostEqual(data['corridor_passable_length_m'], .03, places=6)
        self.assertEqual(data['nonpassable_measurement_status'], 'outside_roi')
        self.assertEqual(data['debug_statistics']['full_frame_valid_depth_ratio'], 17 / 32)
        self.assertIs(data['extrinsics_calibrated'], True)

    def test_debug_statistics_default_off_and_do_not_change_measurements(self):
        self.mask[20:22, 38:40] = 0
        with patch.object(perception.np, 'count_nonzero', side_effect=AssertionError('诊断计数未关闭')):
            basic = self.measure()
        self.assertIsNone(basic.nonpassable.debug_statistics)

        self.config = replace(self.config, enable_debug_statistics=True)
        debug = self.measure()
        self.assertEqual(debug.corridor.length_m, basic.corridor.length_m)
        self.assertEqual(debug.nonpassable.nearest_forward_min_m, basic.nonpassable.nearest_forward_min_m)
        self.assertEqual(debug.nonpassable.nearest_nonpassable_pixel, basic.nonpassable.nearest_nonpassable_pixel)
        stats = debug.to_dict()['debug_statistics']
        self.assertEqual(stats, dict(nonpassable_pixel_count=4, valid_depth_candidate_count=4,
                                     roi_candidate_count=4, corridor_candidate_count=4,
                                     valid_candidate_count=4, full_frame_valid_depth_ratio=1.))

    def test_band_minima_omit_empty_bands_and_share_one_neighbor_check(self):
        self.mask[20:22, 38:40] = 0
        self.mask[10:12, 9:11] = 0
        roi = SpatialROI(.32, 0.)
        corridor = CorridorConfig(target_band_width_m=.08)
        band_edges = corridor.band_edges(roi)
        with patch.object(perception, '_supported_nonpassable', wraps=perception._supported_nonpassable) as check:
            nearest, passable, band_distances = perception._measure_frame(
                self.mask, self.depth, self.K, self.ext, roi, self.config.nonpassable, self.config.depth_range,
                band_edges=band_edges, measure_corridor=True, enable_debug_statistics=False,
            )
            start_m, end_m, status = _corridor_interval(
                passable, band_distances, band_edges, corridor.max_observation_gap_m,
            )
        check.assert_called_once()
        self.assertIsNone(band_distances[0])
        self.assertIsNone(band_distances[3])
        self.assertAlmostEqual(band_distances[1], 1.30, places=6)
        self.assertAlmostEqual(band_distances[2], 1.35, places=6)
        self.assertAlmostEqual(nearest.nearest_forward_min_m, 1.30, places=6)
        self.assertEqual(nearest.nearest_nonpassable_pixel, (38, 21))
        self.assertLess(end_m, band_distances[1])
        self.assertEqual(status, 'measured')

    def test_warning_thresholds_include_both_warning_boundaries(self):
        frame = self.measure()
        for distance, state in ((None, 'UNKNOWN'), (2.999, 'STOP_REQUEST'), (3., 'WARNING'),
                                (5., 'WARNING'), (5.001, 'NORMAL')):
            with self.subTest(distance=distance):
                result = replace(frame, nonpassable=replace(frame.nonpassable, nearest_forward_min_m=distance))
                self.assertEqual(result.warning_state, state)
