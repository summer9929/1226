"""同帧空间测量在单窗口中的绘制、过期保留和异步帧龄检查。"""

from concurrent.futures import Future
from datetime import timedelta
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import oakdseg1 as app
from OAKseg.local_space_perception import CameraExtrinsics, LocalSpaceConfig, LocalSpaceResult, SpatialROI, perceive_local_space


class LocalPreviewTests(unittest.TestCase):
    def setUp(self):
        h, w = 960, 1280
        self.bgr = np.full((h, w, 3), 60, np.uint8)
        self.mask = np.ones((h, w), np.uint8)
        self.mask[:240] = 0
        self.mask[454:456, 642:644] = 0
        self.mask[740:780, 720:752] = 0
        self.depth = np.broadcast_to(1000 + 3 * np.arange(h - 1, -1, -1)[:, None], (h, w)).astype(np.uint16)
        self.depth[-18:] = 0
        self.depth[450:458, 640] = 0
        self.K = [[800., 0., 640.], [0., 800., 480.], [0., 0., 1.]]
        self.ext = CameraExtrinsics([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], [0., 0., .8],
                                    'rectified_rgb', 'test origin', 'test camera', 'nominal_unverified')

    def measure(self):
        return perceive_local_space(self.depth, self.mask, self.K, LocalSpaceConfig(SpatialROI(1.5, .25)),
                                    extrinsics=self.ext)

    def render(self, result):
        frame = app._render_segmentation(self.bgr, self.mask)
        with patch.object(app.cv2, 'putText', wraps=app.cv2.putText) as text, \
                patch.object(app.cv2, 'imshow') as show:
            app._show_preview(frame, 12., result.end_m, result.warning_state, measuring=True)
        labels = [call.args[1] for call in text.call_args_list]
        preview = show.call_args.args[1]
        self.assertEqual(preview.shape, (1080, 1280, 3))
        return preview[120:], labels

    def test_measurement_header_and_mask(self):
        result = self.measure()
        image, labels = self.render(result)
        self.assertEqual(labels, ['FPS: 12.0', f'End: {result.end_m:.2f} m', 'State: STOP_REQUEST'])
        np.testing.assert_equal(image[600, 640], [36, 138, 36])
        np.testing.assert_equal(image[200, 700], [60, 60, 60])
        np.testing.assert_equal(self.bgr[600, 640], [60, 60, 60])
        self.assertEqual(self.mask[454, 642], 0)

    def test_invalid_depth_clears_measurements_but_keeps_mask(self):
        self.render(self.measure())
        self.depth.fill(0)
        image, labels = self.render(self.measure())
        self.assertEqual(labels, ['FPS: 12.0', 'End: N/A', 'State: UNKNOWN'])
        np.testing.assert_equal(image[600, 640], [36, 138, 36])


class PreviewAgeTests(unittest.TestCase):
    def test_stopped_capture_reports_unknown(self):
        pipeline = Mock()
        pipeline.isRunning.return_value = False
        with patch.object(app.cv2, 'imshow'), self.assertRaisesRegex(RuntimeError, 'UNKNOWN'):
            app._preview_loop(None, pipeline, None, None, 25, 500)

    def run_preview(self, times_ms, captures_ms, results, draw_ms=0, *, measuring=True):
        # 每轮先收帧，随后取出上一轮提交的结果。用不同颜色区分两组 RGB。
        now = times_ms[0]
        dai = SimpleNamespace(Clock=SimpleNamespace(now=lambda: timedelta(milliseconds=now)))
        groups = []
        for seq, capture in enumerate(captures_ms):
            if capture is None:
                groups.append(None)
                continue
            rgb = Mock()
            rgb.getTimestamp.return_value = timedelta(milliseconds=capture)
            rgb.getSequenceNum.return_value = seq
            groups.append({'rgb': rgb, 'depth': rgb})

        futures = []
        for i, result in enumerate(results):
            bgr = np.full((960, 1280, 3), 60 + i * 20, np.uint8)
            mask = np.zeros((960, 1280), np.uint8)
            mask[240:] = 1
            future = Future()
            future.set_result((bgr, mask, result))
            futures.append(future)

        times = iter(times_ms[1:])
        def wait_key(_):
            nonlocal now
            now = next(times, None)
            return ord('q') if now is None else -1

        render = app._render_segmentation
        def draw(bgr, mask):
            nonlocal now
            now += draw_ms
            return render(bgr, mask)

        config = LocalSpaceConfig(SpatialROI(1.5, .25)) if measuring else None
        with patch.object(app, 'RGB_WH', (1280, 960)), \
                patch.object(app, 'ThreadPoolExecutor') as pool, \
                patch.object(app, '_check_first_frame') as check, \
                patch.object(app, '_render_segmentation', side_effect=draw) as blend, \
                patch.object(app.cv2, 'imshow') as show, \
                patch.object(app.cv2, 'putText', wraps=app.cv2.putText) as text, \
                patch.object(app.cv2, 'waitKey', side_effect=wait_key), \
                patch.object(app.cv2, 'getWindowProperty', return_value=1), \
                patch.object(app.time, 'monotonic', side_effect=lambda: now / 1000), \
                patch('builtins.print') as output:
            pool.return_value.__enter__.return_value.submit.side_effect = futures
            app._preview_loop(dai, Mock(), Mock(tryGet=Mock(side_effect=groups)), None, 25, 500, config=config)
        check.assert_called_once()
        self.assertEqual(blend.call_count, len(results))
        frames = [call.args[1] for call in show.call_args_list]
        self.assertEqual({frame.shape for frame in frames}, {(1080 if measuring else 1000, 1280, 3)})
        labels = [call.args[1] for call in text.call_args_list]
        return frames, labels, [call.args[0] for call in output.call_args_list]

    def test_preview_holds_same_overlay_until_next_result(self):
        frames, labels, reports = self.run_preview(
            [0, 500, 501, 1000], [0, None, 501, None], [None, None], measuring=False)
        self.assertEqual(labels, ['FPS: 0.0  WAITING', 'FPS: 0.0', 'FPS: 0.0  STALE', 'FPS: 2.0'])
        self.assertEqual(reports, ['FPS: 2.0'])
        _, fresh, stale, recovered = frames
        np.testing.assert_array_equal(fresh[40:], stale[40:])
        np.testing.assert_equal(stale[40, 10], [60, 60, 60])
        np.testing.assert_equal(stale[640, 10], [36, 138, 36])
        np.testing.assert_equal(recovered[640, 10], [48, 150, 48])

    def test_late_result_is_preview_only_even_if_expired_during_blending(self):
        for finish_ms, draw_ms in ((501, 0), (490, 20)):
            with self.subTest(finish_ms=finish_ms):
                frames, labels, _ = self.run_preview(
                    [0, finish_ms], [0, None], [LocalSpaceResult(1.4, 'STOP_REQUEST')], draw_ms)
                self.assertEqual(labels[2::3], ['State: WAITING', 'State: STALE'])
                self.assertEqual(labels[-2], 'End: N/A')
                np.testing.assert_equal(frames[-1][720, 10], [36, 138, 36])

    def test_reports_drop_expired_warning_and_resume_with_fresh_measurement(self):
        frames, labels, reports = self.run_preview(
            [0, 800, 1000, 1301, 2000, 2900, 3000],
            [None, 800, None, None, None, 2900, None],
            [LocalSpaceResult(1.4, 'STOP_REQUEST'), LocalSpaceResult(8., 'NORMAL')])
        self.assertEqual(labels[2::3], ['State: WAITING', 'State: STOP_REQUEST', 'State: STALE',
                                        'State: STALE', 'State: NORMAL'])
        self.assertEqual(reports, ['FPS: 1.0 | End: 1.40 m | State: STOP_REQUEST',
                                   'FPS: 0.0 | End: N/A | State: STALE',
                                   'FPS: 1.0 | End: 8.00 m | State: NORMAL'])
        np.testing.assert_array_equal(frames[1][120:], frames[3][120:])
