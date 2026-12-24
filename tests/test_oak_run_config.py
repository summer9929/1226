"""离线验证 OAK 入口参数与单帧空间测量配置的对应关系。"""

from contextlib import redirect_stderr
from dataclasses import asdict
from io import StringIO
import unittest

from oakdseg1 import _parse_args
from OAKseg.local_space_perception import (
    CorridorConfig, DepthRange, LocalSpaceConfig, NonpassableConfig, SpatialROI,
)


class OakRunConfigTests(unittest.TestCase):
    def test_capture_options_preserve_segmentation_only(self):
        args, config = _parse_args([])
        self.assertIsNone(config)
        self.assertEqual(args.fps, 25)
        args, config = _parse_args(['--fps', '12', '--max-frame-age-ms', '225'])
        self.assertIsNone(config)
        self.assertEqual((args.fps, args.max_frame_age_ms), (12, 225))

    def test_vehicle_dimensions_enable_measurement_with_existing_defaults(self):
        _, config = _parse_args(['--vehicle-width-m', '1.5', '--safety-margin-m', '0'])
        self.assertEqual(config, LocalSpaceConfig(roi=SpatialROI(1.5, 0)))
        self.assertFalse(config.enable_debug_statistics)
        self.assertEqual((config.roi.roi_x_min_m, config.roi.roi_x_max_m, config.roi.roi_width_m), (0, 10, 6))

    def test_all_measurement_fields_are_configurable(self):
        expected = LocalSpaceConfig(
            roi=SpatialROI(vehicle_width_m=1.6, safety_margin_m=.15,
                           roi_x_min_m=.4, roi_x_max_m=8., roi_width_m=2.6),
            depth_range=DepthRange(min_depth_m=.15, max_depth_m=14.),
            corridor=CorridorConfig(target_band_width_m=.23, max_observation_gap_m=.14),
            nonpassable=NonpassableConfig(depth_neighbor_size=9, neighbor_stride_px=2,
                                          min_depth_neighbor_support=4, min_nonpassable_support=0,
                                          depth_consistency_threshold_m=.035, depth_noise_m_per_m2=.005,
                                          max_neighbor_distance_m=.12),
            enable_debug_statistics=True,
        )
        argv = ['--enable-debug-statistics']
        config_groups = asdict(expected)
        config_groups.pop('enable_debug_statistics')
        for group, values in config_groups.items():
            for name, value in values.items():
                if name in ('depth_noise_m_per_m2', 'max_neighbor_distance_m'):
                    name = f'{group}_{name}'
                argv.extend(['--' + name.replace('_', '-'), str(value)])
        _, config = _parse_args(argv)
        self.assertEqual(config, expected)

    def test_measurement_options_require_both_vehicle_dimensions(self):
        for argv in (['--vehicle-width-m', '1.5'], ['--safety-margin-m', '0'],
                     ['--min-depth-m', '0.3'], ['--target-band-width-m', '0.2'],
                     ['--roi-width-m', '3'], ['--min-nonpassable-support', '0'], ['--enable-debug-statistics']):
            with self.subTest(argv=argv), redirect_stderr(StringIO()) as stderr:
                with self.assertRaises(SystemExit) as failure:
                    _parse_args(argv)
                self.assertEqual(failure.exception.code, 2)
                self.assertIn('--vehicle-width-m', stderr.getvalue())
                self.assertIn('--safety-margin-m', stderr.getvalue())

    def test_invalid_measurement_settings_report_configuration_error(self):
        base = ['--vehicle-width-m', '1.5', '--safety-margin-m', '.25']
        for options in (['--roi-width-m', '1.99'], ['--min-depth-m', '2', '--max-depth-m', '1'],
                        ['--roi-x-min-m', '-0.1'], ['--roi-x-min-m', '3', '--roi-x-max-m', '3'],
                        ['--roi-x-max-m', 'inf'],
                        ['--target-band-width-m', '0'], ['--max-observation-gap-m', '-0.1'],
                        ['--depth-neighbor-size', '4'], ['--min-depth-neighbor-support', '9'],
                        ['--max-observation-gap-m', 'nan']):
            with self.subTest(options=options), redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit) as failure:
                    _parse_args(base + options)
                self.assertEqual(failure.exception.code, 2)
