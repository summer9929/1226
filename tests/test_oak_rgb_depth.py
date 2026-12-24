"""离线验证深度换算工具及相机端对齐的 RGB-D 入口。"""

from dataclasses import replace
from datetime import timedelta
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

try:
    import depthai as dai
except ImportError:
    dai = None

from OAKseg.oak_rgb_depth import RgbDepthGeometry


class ModelGridTests(unittest.TestCase):
    def test_native_camera_grid_preserves_millimeters_and_rejects_old_crop(self):
        import main
        import oakdseg1 as app
        from utils import realtime_segmentation as realtime

        opts = main.get_argparser().parse_args(['--dataset', 'segorfd', '--model', main.DUAL_MODEL])
        config = main.get_preprocess_config(4, dataset=opts.dataset)
        checkpoint = main.checkpoint_metadata(opts, config)
        checkpoint['model_state'] = {}
        with patch.object(realtime, 'read_model_checkpoint', return_value=checkpoint), \
                patch.object(realtime, 'build_model', return_value=Mock()):
            segmentor = realtime.SimpleSegmentor('test.pth', device='cpu', camera_wh=(640, 480))
            checkpoint['dataset'] = 'odin1'
            with self.assertRaisesRegex(ValueError, 'segorfd'):
                realtime.SimpleSegmentor('old.pth', device='cpu', camera_wh=(640, 480))

        rgb, depth = Mock(), Mock()
        rgb.getCvFrame.return_value = np.zeros((480, 640, 3), np.uint8)
        raw = np.full((480, 640), 1550, np.uint16)
        raw[0, :2] = [0, 65535]
        depth.getFrame.return_value = raw
        segmentor.model.return_value = torch.zeros((1, 2, 480, 640))
        _, mask, result = app._process_segmentation_frame({'rgb': rgb, 'depth': depth}, segmentor)
        inputs = segmentor.model.call_args.args[0]
        expected = (1.55 - config.depth_mean) / config.depth_std
        torch.testing.assert_close(inputs[0, 3, 0, :3], torch.tensor([0., 0., expected]))
        self.assertEqual(raw[0, 1], 65535)
        self.assertEqual(mask.shape, raw.shape)
        self.assertIsNone(result)

    def test_isolated_prediction_cannot_vote_for_itself_after_resize(self):
        import oakdseg1 as app
        from OAKseg.local_space_perception import CameraExtrinsics

        args, config = app._parse_args(['--vehicle-width-m', '1.5', '--safety-margin-m', '0.25'])
        self.assertEqual(args.weights.name, 'best_orfd_city_rgbd.pth')
        ext = CameraExtrinsics([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], [0., 0., .8],
                               'rectified_rgb', 'test origin', 'test camera', 'nominal_unverified')
        rgb, depth = Mock(), Mock()
        rgb.getTransformation.return_value.getIntrinsicMatrix.return_value = [
            [800., 0., 640.], [0., 800., 480.], [0., 0., 1.]]
        # 水平相机高 0.8 m，合成平路最远处为 8 m。
        plane = np.zeros((960, 1280), np.uint16)
        plane[560:] = np.rint(640000 / np.arange(80, 480)[:, None])
        small = (plane[::2, ::2] > 0).astype(np.uint8)
        small[400, 320] = 0
        depth.getFrame.return_value = plane
        segmentor = Mock()
        segmentor.predict.return_value = small

        def measure():
            with patch.object(app, 'RGB_WH', (1280, 960)):
                _, mask, result = app._process_segmentation_frame(
                    {'rgb': rgb, 'depth': depth}, segmentor, config=config, installation=ext)
            np.testing.assert_array_equal(mask, small.repeat(2, 0).repeat(2, 1))
            return result

        clear = measure()
        self.assertEqual(clear.warning_state, 'NORMAL')
        self.assertAlmostEqual(clear.end_m, 8.)
        # 第二个独立预测点可提供语义支持。
        small[400, 321] = 0
        self.assertEqual(measure().warning_state, 'STOP_REQUEST')
        small[400, 321] = 1
        small[392:400, 320] = 0
        self.assertEqual(measure().warning_state, 'STOP_REQUEST')
        # 即使语义点仍孤立，近处真实的高度和深度突变仍需触发几何阻断。
        small[392:400, 320] = 1
        plane[760:808, 605:675] = 1500
        self.assertEqual(measure().warning_state, 'STOP_REQUEST')


@unittest.skipUnless(dai is not None and dai.__version__.startswith('3.'), '需要 DepthAI v3')
class RgbDepthGeometryTests(unittest.TestCase):
    size = (160, 120)
    K = [[135., 0., 79.5], [0., 140., 59.5], [0., 0., 1.]]

    def make_frames(self, rotation, translation, rgb_K=None):
        source_size = (80, 60)
        source_K = [[65., 0., 39.5], [0., 65., 29.5], [0., 0., 1.]]
        rgb_socket = dai.CameraBoardSocket.CAM_A
        source_socket = dai.CameraBoardSocket.CAM_B
        timestamp = dai.Clock.now()

        def make(size, K, R, t, socket, fmt, image):
            ext = dai.Extrinsics(R.tolist(), dai.Point3f(*t), rgb_socket, dai.LengthUnit.MILLIMETER)
            transform = dai.ImgTransformation(*size, K, dai.CameraModel.Perspective, [0.] * 14, ext)
            frame = dai.ImgFrame()
            frame.setSize(*size)
            frame.setType(fmt)
            frame.setData(image.tobytes())
            frame.setInstanceNum(int(socket))
            frame.setTransformation(transform)
            frame.setTimestamp(timestamp)
            frame.setSequenceNum(123)
            return frame

        source = make(source_size, source_K, rotation, translation, source_socket,
                      dai.ImgFrame.Type.RAW16, np.full(source_size[::-1], 1500, np.uint16))
        rgb = make(self.size, self.K if rgb_K is None else rgb_K, np.eye(3), (0., 0., 0.),
                   rgb_socket, dai.ImgFrame.Type.NV12, np.zeros((180, 160), np.uint8))
        return rgb, source

    def align(self, rgb, source):
        with dai.Pipeline(False) as pipeline:
            node = pipeline.create(dai.node.ImageAlign)
            node.setRunOnHost(True)
            node.setOutputSize(*self.size)
            source_queue = node.input.createInputQueue()
            rgb_queue = node.inputAlignTo.createInputQueue()
            aligned_queue = node.outputAligned.createOutputQueue()
            passthrough_queue = node.passthroughInput.createOutputQueue()
            pipeline.start()
            rgb_queue.send(rgb)
            source_queue.send(source)
            end = time.monotonic() + 5
            messages = []
            for queue in (aligned_queue, passthrough_queue):
                frame = queue.tryGet()
                while frame is None and time.monotonic() < end:
                    time.sleep(.005)
                    frame = queue.tryGet()
                self.assertIsNotNone(frame, 'ImageAlign 缺少输出帧')
                messages.append(frame)
            return messages

    def device_aligned_group(self, depth):
        rgb, aligned = self.make_frames(np.eye(3), (0., 0., 0.))
        aligned.setSize(*self.size)
        aligned.setData(depth.tobytes())
        aligned.setTransformation(rgb.getTransformation())
        aligned.setInstanceNum(rgb.getInstanceNum())
        return {'rgb': rgb, 'depth': aligned}

    def test_realtime_pipeline_aligns_and_syncs_two_streams_on_device(self):
        import oakdseg1

        pipeline = Mock()
        rgb, left, right, stereo, sync = [Mock() for _ in range(5)]
        pipeline.create.side_effect = (rgb, left, right, stereo, sync)
        sync.inputs = {'rgb': Mock(), 'depth': Mock()}
        queue = oakdseg1.build_capture(pipeline, dai, 25)

        self.assertEqual([call.args[0] for call in pipeline.create.call_args_list],
                         [dai.node.Camera, dai.node.Camera, dai.node.Camera,
                          dai.node.StereoDepth, dai.node.Sync])
        rgb_out = rgb.build.return_value.requestOutput.return_value
        self.assertEqual([call.args[0] for call in rgb_out.link.call_args_list],
                         [stereo.inputAlignTo, sync.inputs['rgb']])
        stereo.depth.link.assert_called_once_with(sync.inputs['depth'])
        sync.setRunOnHost.assert_called_once_with(False)
        sync.setSyncThreshold.assert_called_once_with(timedelta(milliseconds=20))
        sync.out.createOutputQueue.assert_called_once_with(maxSize=1, blocking=False)
        self.assertIs(queue, sync.out.createOutputQueue.return_value)

    def test_realtime_first_frame_validates_alignment_metadata(self):
        import oakdseg1

        depth = np.full(self.size[::-1], 1550, np.uint16)
        group = self.device_aligned_group(depth)
        with patch.object(oakdseg1, 'RGB_WH', self.size):
            oakdseg1._check_first_frame(group, dai)
            group['depth'].setType(dai.ImgFrame.Type.RAW8)
            with self.assertRaisesRegex(ValueError, 'RAW16'):
                oakdseg1._check_first_frame(group, dai)
            group['depth'].setType(dai.ImgFrame.Type.RAW16)
            different_K = np.array(self.K)
            different_K[0, 2] -= 1
            another_rgb, _ = self.make_frames(np.eye(3), (0., 0., 0.), different_K.tolist())
            group['depth'].setTransformation(another_rgb.getTransformation())
            with self.assertRaisesRegex(ValueError, '内参不一致'):
                oakdseg1._check_first_frame(group, dai)
            group['depth'].setSize(self.size[0] - 1, self.size[1])
            with self.assertRaisesRegex(ValueError, 'Depth='):
                oakdseg1._check_first_frame(group, dai)

    def test_sdk_alignment_axial_shift_rotation_and_geometry_changes(self):
        geometry = RgbDepthGeometry(dai)
        angle = np.deg2rad(8)
        c, s = np.cos(angle), np.sin(angle)
        yaw = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        for rotation, translation, fx in [(np.eye(3), (75., 0., 0.), 135.),
                                         (np.eye(3), (75., 0., 50.), 135.),
                                         (yaw, (75., 0., 50.), 135.),
                                         (yaw, (75., 0., 50.), 155.)]:
            with self.subTest(t=translation, fx=fx, R=rotation):
                rgb_K = np.array(self.K)
                rgb_K[0, 0] = fx
                rgb, source = self.make_frames(rotation, translation, rgb_K.tolist())
                aligned, passthrough = self.align(rgb, source)
                depth = aligned.getFrame()
                corrected, K = geometry.convert(rgb, aligned, passthrough, depth)
                again, _ = geometry.convert(rgb, aligned, passthrough, depth)
                np.testing.assert_array_equal(again, corrected)
                np.testing.assert_array_equal(K, rgb_K)
                # 将 RGB 射线上的计算结果独立变换回源系。整个输入平面的源 Z 为 1500 mm。
                v, u = np.nonzero(depth)
                self.assertGreater(u.size, 1000)
                rays = np.linalg.solve(K, np.array([u, v, np.ones_like(u)]))
                xyz_rgb = (rays * corrected[v, u]).T
                xyz_source = (xyz_rgb - translation) @ rotation
                np.testing.assert_allclose(xyz_source[:, 2], 1500, rtol=0, atol=0.55)
                self.assertTrue(np.all(corrected[depth == 0] == 0))
                self.assertTrue(np.all(depth[v, u] == 1500))
                if rotation[0, 2] != 0:
                    self.assertGreater(np.ptp(corrected[v, u]), 100)

    def test_invalid_values_overflow_and_frame_pairing(self):
        geometry = RgbDepthGeometry(dai)
        for tz, values, expected in [(-11., [0, 65535, 10, 30], [0, 65535, 0, 19]),
                                     (50., [0, 65535, 65500, 1500], [0, 65535, 0, 1550])]:
            rgb, source = self.make_frames(np.eye(3), (75., 0., tz))
            aligned, source = self.align(rgb, source)
            depth = aligned.getFrame().copy()
            depth[60, 78:82] = values
            corrected, _ = geometry.convert(rgb, aligned, source, depth)
            np.testing.assert_array_equal(corrected[60, 78:82], expected)
            np.testing.assert_array_equal(depth[60, 78:82], values)
        source.setSequenceNum(source.getSequenceNum() + 1)
        with self.assertRaises(ValueError):
            geometry.convert(rgb, aligned, source, depth)
        source.setSequenceNum(aligned.getSequenceNum())
        source.setTimestamp(aligned.getTimestamp() + timedelta(milliseconds=1))
        with self.assertRaises(ValueError):
            geometry.convert(rgb, aligned, source, depth)

    def test_realtime_segmentation_uses_rgb_axial_depth(self):
        import oakdseg1
        from main import get_preprocess_config, get_transforms
        from utils.realtime_segmentation import SimpleSegmentor

        depth = np.full(self.size[::-1], 1550, np.uint16)
        depth[58:60, 78:80] = 0
        depth[58:60, 80:82] = 65535

        def model(inputs):
            # 1550 mm -> floor(1.55 * 256) = 396。两个缺测码在标准化后都应为零。
            expected = (396 / 256 - config.depth_mean) / config.depth_std
            torch.testing.assert_close(inputs[0, 3, 29, 38:41], torch.tensor([expected, 0., 0.]))
            logits = inputs.new_zeros((1, 2, 60, 80))
            logits[0, 1, :, 40:] = 1
            return logits

        config = replace(get_preprocess_config(4, dataset='segorfd'), source_size_hw=self.size[::-1],
                         crop_size_hw=self.size[::-1], input_size_hw=(60, 80))
        segmentor = SimpleSegmentor.__new__(SimpleSegmentor)
        segmentor.config, segmentor.model, segmentor.device = config, model, 'cpu'
        segmentor.requires_depth, segmentor.num_classes = True, 2
        _, segmentor.preprocess = get_transforms(config)
        group = self.device_aligned_group(depth)
        with patch.object(oakdseg1, 'RGB_WH', self.size):
            bgr, mask, result = oakdseg1._process_segmentation_frame(group, segmentor)
        self.assertIsNone(result)
        np.testing.assert_array_equal(group['depth'].getFrame(), depth)
        self.assertEqual(mask.shape, self.size[::-1])
        np.testing.assert_array_equal(mask[:, :80], 0)
        np.testing.assert_array_equal(mask[:, 80:], 1)

        sample = np.full_like(bgr, 50)
        preview = oakdseg1._render_segmentation(sample, mask)
        np.testing.assert_array_equal(preview[75, 20], [50, 50, 50])
        np.testing.assert_array_equal(preview[75, 120], [30, 132, 30])
        np.testing.assert_array_equal(sample, 50)

    def test_live_worker_shares_aligned_depth_and_preserves_installation_extrinsics(self):
        import oakdseg1
        from OAKseg.local_space_perception import CameraExtrinsics, LocalSpaceConfig, SpatialROI
        depth = np.full(self.size[::-1], 1550, np.uint16)
        group = self.device_aligned_group(depth)
        config = LocalSpaceConfig(SpatialROI(1.5, .25))
        mount = CameraExtrinsics([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], [.25, 0., .8],
                                 'physical_rgb', 'test origin', 'test camera', 'nominal_unverified')
        mask = np.ones((60, 80), dtype=np.uint8)
        mask[29:31, 49:51] = 0
        segmentor = Mock()
        segmentor.predict.return_value = mask
        with patch.object(oakdseg1, 'RGB_WH', self.size), \
                patch.object(oakdseg1, 'perceive_local_space', wraps=oakdseg1.perceive_local_space) as perceive:
            bgr, actual_mask, result = oakdseg1._process_segmentation_frame(
                group, segmentor, dai=dai, config=config, installation=mount)
        self.assertEqual((segmentor.predict.call_count, perceive.call_count), (1, 1))
        self.assertIs(segmentor.predict.call_args.args[0], bgr)
        self.assertEqual(segmentor.predict.call_args.kwargs['depth_encoding'], 'millimeters')
        np.testing.assert_array_equal(segmentor.predict.call_args.args[1], depth)
        np.testing.assert_array_equal(perceive.call_args.args[0], depth)
        np.testing.assert_array_equal(perceive.call_args.args[2], self.K)
        self.assertIs(actual_mask, perceive.call_args.args[1])
        self.assertEqual(result.warning_state, 'STOP_REQUEST')
        np.testing.assert_allclose(perceive.call_args.kwargs['extrinsics'].t_vc_m, [.25, 0., .8])
        self.assertFalse(perceive.call_args.kwargs['extrinsics'].calibrated)

    def test_nearest_point_uses_rgb_axial_depth_after_host_alignment(self):
        from OAKseg.local_space_perception import CameraExtrinsics, project_pixels
        from oakdseg1 import measurement_extrinsics

        rgb, source = self.make_frames(np.eye(3), (75., 0., 50.))
        source_mm = np.full((60, 80), 1500, np.uint16)
        source_mm[26:33, 36:43] = 1000
        source.setData(source_mm.tobytes())
        aligned, passthrough = self.align(rgb, source)
        depth, K = RgbDepthGeometry(dai).convert(rgb, aligned, passthrough, aligned.getFrame())
        mount = CameraExtrinsics([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], [.25, 0., .8],
                                 'physical_rgb', 'test origin', 'test camera', 'nominal_unverified')
        mask = np.zeros_like(depth, dtype=np.uint8)
        v, u = np.nonzero(depth)
        points = project_pixels(mask, depth, K, measurement_extrinsics(dai, rgb, mount), u, v)
        nearest = np.nanargmin(points.vehicle_xyz_m[:, 0])
        self.assertAlmostEqual(points.vehicle_xyz_m[nearest, 0], 1.30, places=6)
        self.assertEqual(depth[v[nearest], u[nearest]], 1050)

    def test_reject_wrong_target_metadata_and_grid(self):
        geometry = RgbDepthGeometry(dai)
        rgb, source = self.make_frames(np.eye(3), (75., 0., 5.))
        aligned, source = self.align(rgb, source)
        depth = aligned.getFrame()
        with self.assertRaises(ValueError):
            geometry.convert(rgb, aligned, source, depth[::2])
        with self.assertRaises(ValueError):
            geometry.convert(rgb, aligned, source, depth.astype(float))
        changed_k = np.array(self.K)
        changed_k[0, 2] -= 1
        different_rgb, _ = self.make_frames(np.eye(3), (75., 0., 5.), changed_k.tolist())
        with self.assertRaises(ValueError):
            geometry.convert(different_rgb, aligned, source, depth)

    def test_undistorted_rgb_with_empty_distortion_vector(self):
        geometry = RgbDepthGeometry(dai)
        rgb, source = self.make_frames(np.eye(3), (75., 0., 50.))
        transform = rgb.getTransformation()
        transform.setDistortionCoefficients([])
        rgb.setTransformation(transform)
        aligned, passthrough = self.align(rgb, source)
        self.assertEqual(aligned.getTransformation().getDistortionCoefficients(), [])
        corrected, _ = geometry.convert(rgb, aligned, passthrough, aligned.getFrame())
        self.assertEqual(int(corrected[60, 80]), 1550)
