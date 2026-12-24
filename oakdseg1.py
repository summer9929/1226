"""OAK-D S2 实时 RGB-D 分割预览。指定车宽和单侧余量后，测量走廊前向可通行远端并分级预警。"""
# 纯预览：python oakdseg1.py --fps 25
# 空间测量：python oakdseg1.py --fps 25 --vehicle-width-m 1.0 --safety-margin-m 0.10
# 测量时请按实车设置车宽、单侧余量和 OAKseg/camera_extrinsics.json 中的相机安装外参。

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch

from network.dual_branch import DualBranchDeepLabV3Plus
from OAKseg.local_space_perception import (
    DEFAULT_EXTRINSICS, CorridorConfig, DepthRange, LocalSpaceConfig, NonpassableConfig, SpatialROI,
    load_extrinsics, perceive_local_space,
)
from utils.realtime_segmentation import SimpleSegmentor


# OpenCV 和 DepthAI 的尺寸参数均按 (宽, 高) 传递，数组形状则按 (高, 宽)。
RGB_WH = (640, 480)
STEREO_WH = (1280, 800)
NO_FRAME_TIMEOUT_S = 10.0
WINDOW_NAME = 'OAK-D S2 | RGB-D Segmentation'
DEFAULT_WEIGHTS = Path(__file__).resolve().parent / 'checkpoints' / 'best_orfd_city_rgbd.pth'


def build_capture(pipeline, dai, fps):
    """在 RVC2 相机端完成双目深度对齐和 RGB-D 两路同步。"""
    rgb = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
    left = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
    right = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)

    # 与数据集采集时的双目配置保持一致，输出毫米深度。
    stereo = pipeline.create(dai.node.StereoDepth)
    stereo.setLeftRightCheck(True)
    stereo.setExtendedDisparity(False)
    stereo.setSubpixel(True)
    stereo.setSubpixelFractionalBits(5)
    stereo_config = stereo.initialConfig
    stereo_config.setDepthUnit(dai.LengthUnit.MILLIMETER)
    stereo_config.setConfidenceThreshold(55)
    stereo_config.setLeftRightCheckThreshold(10)
    stereo_config.setMedianFilter(dai.StereoDepthConfig.MedianFilter.MEDIAN_OFF)
    post = stereo_config.postProcessing
    post.speckleFilter.enable = False
    post.spatialFilter.enable = False
    post.temporalFilter.enable = False
    post.decimationFilter.decimationFactor = 1
    stereo.setDisparityToDepthUseSpecTranslation(False)

    rgb_out = rgb.requestOutput(RGB_WH, type=dai.ImgFrame.Type.BGR888p,
                                fps=fps, enableUndistortion=True)
    left.requestOutput(STEREO_WH, fps=fps).link(stereo.left)
    right.requestOutput(STEREO_WH, fps=fps).link(stereo.right)

    rgb_out.link(stereo.inputAlignTo)

    sync = pipeline.create(dai.node.Sync)
    sync.setRunOnHost(False)
    sync.setSyncThreshold(timedelta(seconds=0.5 / fps))
    sync.setSyncAttempts(-1)  # 仅输出达到时间差要求的成组帧。
    rgb_out.link(sync.inputs['rgb'])
    stereo.depth.link(sync.inputs['depth'])
    return sync.out.createOutputQueue(maxSize=1, blocking=False)


def _group_time(group):
    """以较早曝光的帧为整组帧龄的起点，时间戳与 dai.Clock 使用同一时基。"""
    rgb_ts = group['rgb'].getTimestamp()
    depth_ts = group['depth'].getTimestamp()
    return min(rgb_ts, depth_ts).total_seconds(), abs((rgb_ts - depth_ts).total_seconds()) * 1000


def _check_first_frame(group, dai):
    """检查首组 RGB 和相机端对齐深度的网格与内参。"""
    rgb, depth = group['rgb'], group['depth']
    rgb_size = (rgb.getWidth(), rgb.getHeight())
    depth_size = (depth.getWidth(), depth.getHeight())
    if rgb_size != RGB_WH or depth_size != RGB_WH:
        raise ValueError(f'需要 {RGB_WH} 的 RGB 和对齐深度，收到 RGB={rgb_size}, Depth={depth_size}')
    if depth.getType() != dai.ImgFrame.Type.RAW16:
        raise ValueError(f'对齐深度应为 RAW16，实际为 {depth.getType()}')
    k_rgb = np.asarray(rgb.getTransformation().getIntrinsicMatrix(), dtype=np.float64)
    k_depth = np.asarray(depth.getTransformation().getIntrinsicMatrix(), dtype=np.float64)
    for K in (k_rgb, k_depth):
        if K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
            raise ValueError('RGB 或对齐深度内参无效')
    if not np.allclose(k_rgb, k_depth, rtol=0, atol=1e-3):
        raise ValueError('RGB 与对齐深度内参不一致，请检查相机端对齐')


def measurement_extrinsics(dai, rgb, installation):
    """取得适用于本帧 K 和 rgb_z_mm 的外参，可在帧标定更新时重新调用。"""
    if installation.camera_frame == 'rectified_rgb':
        return installation
    ext = rgb.getTransformation().getExtrinsics()
    if ext.toCameraSocket != dai.CameraBoardSocket.CAM_A or not ext.hasValidRotationMatrix():
        raise ValueError('RGB 帧缺少到物理 CAM_A 的有效外参')
    return installation.for_rectified_rgb(ext.getTransformationMatrix(False, dai.LengthUnit.METER))


def _process_segmentation_frame(group, segmentor, *, dai=None, config=None, installation=None):
    """后台处理同一 RGB-D 同步组，分割和空间测量共用原始毫米深度。"""
    rgb, depth = group['rgb'], group['depth']
    bgr = rgb.getCvFrame()
    rgb_z_mm = depth.getFrame()
    # 只将模型输入中的相机缺测码统一为 0，测距始终使用原始毫米图。
    depth_for_model = np.where(rgb_z_mm == 65535, np.uint16(0), rgb_z_mm)
    mask_small = segmentor.predict(bgr, depth_for_model, depth_encoding='millimeters')
    resize = mask_small.shape != rgb_z_mm.shape
    mask = cv2.resize(mask_small, RGB_WH, interpolation=cv2.INTER_NEAREST) if resize else mask_small
    if config is None:
        return bgr, mask, None

    # 模型网格上的 3×3 计数包含中心点，最多 9 票。至少还需一个非通行邻点。
    nonroad = (mask_small == 0).astype(np.uint8)
    counts = cv2.boxFilter(nonroad, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
    candidates = nonroad & (counts >= 2)
    if resize:
        candidates = cv2.resize(candidates, RGB_WH, interpolation=cv2.INTER_NEAREST)
    intrinsic = np.asarray(rgb.getTransformation().getIntrinsicMatrix(), dtype=np.float64)
    ext = measurement_extrinsics(dai, rgb, installation)
    result = perceive_local_space(rgb_z_mm, mask, intrinsic, config, extrinsics=ext,
                                  semantic_candidates=candidates)
    return bgr, mask, result


_FONT = cv2.FONT_HERSHEY_SIMPLEX
_GREEN = np.array([[[0, 255, 0]]], dtype=np.uint8)
_WHITE = (245, 245, 245)
_LINE_HEIGHT = 40
_STATE_COLORS = {
    'WAITING': _WHITE,
    'PREVIEW': _WHITE,
    'STALE': (0, 165, 255),
    'NORMAL': (0, 235, 0),
    'WARNING': (0, 235, 255),
    'STOP_REQUEST': (30, 50, 255),
    'UNKNOWN': _WHITE,
}


def _preview_lines(fps, end_m, state, measuring):
    fps_text = f'FPS: {fps:.1f}'
    if not measuring:
        # 纯预览只提示采集等待或过期，避免把未启用的测距误报为 UNKNOWN。
        return (fps_text if state == 'PREVIEW' else f'{fps_text}  {state}',)
    end_text = 'N/A' if end_m is None else f'{end_m:.2f} m'
    return fps_text, f'End: {end_text}', f'State: {state}'


def _show_preview(frame, fps, end_m, state, *, measuring, report=False):
    lines = _preview_lines(fps, end_m, state, measuring)
    header = np.full((_LINE_HEIGHT * len(lines), frame.shape[1], 3), 28, dtype=np.uint8)
    for i, line in enumerate(lines):
        color = _STATE_COLORS[state] if i == len(lines) - 1 else _WHITE
        cv2.putText(header, line, (12, 30 + 39 * i), _FONT, .94, color, 2, cv2.LINE_AA)
    cv2.imshow(WINDOW_NAME, cv2.vconcat((header, frame)))
    if report:
        print(' | '.join(lines), flush=True)


def _render_segmentation(bgr, mask):
    """只合成同一同步组的 RGB 和掩码，状态栏可独立刷新。"""
    blended = cv2.addWeighted(bgr, 0.6, _GREEN, 0.4, 0)
    frame = bgr.copy()
    cv2.copyTo(blended, mask, frame)
    return frame


def _preview_loop(dai, pipeline, queue, segmentor, fps, max_age_ms, *, config=None, installation=None):
    """主线程刷新窗口和检查结果帧龄，后台处理最新的同步帧组。"""
    last_received = report_start = time.monotonic()
    processing = waiting = None
    prev_seq = prev_capture = None
    preview = np.zeros((*RGB_WH[::-1], 3), dtype=np.uint8)
    preview_capture = active_result = None
    state = 'WAITING'
    shown = 0
    display_fps = 0.0
    sync_limit_ms = 500.0 / fps + 0.001  # 允许一微秒的时间表示舍入。
    measuring = config is not None
    _show_preview(preview, display_fps, None, state, measuring=measuring)
    with ThreadPoolExecutor(max_workers=1) as workers:
        while pipeline.isRunning():
            group = queue.tryGet()
            if group is not None:
                seq = group['rgb'].getSequenceNum()
                capture_s, delta_ms = _group_time(group)
                if delta_ms > sync_limit_ms:
                    raise ValueError(f'UNKNOWN | 同步时间差超限：{delta_ms:.2f} ms')
                first = prev_seq is None
                if first or (seq > prev_seq and capture_s > prev_capture):
                    if first:
                        _check_first_frame(group, dai)
                    prev_seq, prev_capture = seq, capture_s
                    last_received = time.monotonic()
                    waiting = group, capture_s  # 只留最新一组待处理帧。

            updated = processing is not None and processing[0].done()
            if updated:
                future, preview_capture = processing
                bgr, mask, active_result = future.result()
                processing = None
                preview = _render_segmentation(bgr, mask)
                shown += 1

            if waiting is not None and processing is None:
                next_group, capture_s = waiting
                waiting = None
                future = workers.submit(_process_segmentation_frame, next_group, segmentor,
                                        dai=dai, config=config, installation=installation)
                processing = future, capture_s

            # 合成耗时也计入帧龄。过期后只保留预览像素，撤销用于停障、避障的测量结果。
            if preview_capture is not None:
                age_ms = (dai.Clock.now().total_seconds() - preview_capture) * 1000
                if not 0 <= age_ms <= max_age_ms:
                    preview_capture = active_result = None
                    state = 'STALE'
                    updated = True
                elif updated:
                    state = active_result.warning_state if active_result is not None else 'PREVIEW'

            now = time.monotonic()
            if now - last_received > NO_FRAME_TIMEOUT_S:
                raise RuntimeError(f'UNKNOWN | {NO_FRAME_TIMEOUT_S:g} 秒内未收到新的同步 RGB-D 帧')

            elapsed = now - report_start
            report = elapsed >= 1
            if report:
                display_fps = shown / elapsed
                shown = 0
                report_start = now
            if updated or report:
                end_m = active_result.end_m if active_result is not None else None
                _show_preview(preview, display_fps, end_m, state, measuring=measuring, report=report)

            key = cv2.waitKey(1 if group is not None else 5) & 0xFF
            if key in (ord('q'), ord('Q'), 27) or cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                return
        raise RuntimeError('UNKNOWN | DepthAI 采集管线已停止，请检查相机连接')


def run_camera(dai, segmentor, fps, max_age_ms, *,
               config=None, installation=None):
    if not dai.Device.getAllAvailableDevices():
        raise RuntimeError('DepthAI 未发现可用的 OAK 相机，请检查 USB 连接和相机占用状态')
    with dai.Pipeline() as pipeline:
        device = pipeline.getDefaultDevice()
        if device.getPlatform() != dai.Platform.RVC2:
            raise RuntimeError('本程序使用 OAK-D S2（RVC2）的相机端对齐')
        print(f'采集设备 {device.getDeviceName()}，平台 {device.getPlatform()}，'
              f'请求 {fps} FPS，帧龄上限 {max_age_ms:g} ms。Q 或 Esc 退出。', flush=True)
        queue = build_capture(pipeline, dai, fps)
        pipeline.start()
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        try:
            cv2.resizeWindow(WINDOW_NAME, 800, 675 if config is not None else 650)
            _preview_loop(dai, pipeline, queue, segmentor, fps, max_age_ms,
                          config=config, installation=installation)
        finally:
            cv2.destroyAllWindows()


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extrinsics', type=Path, default=DEFAULT_EXTRINSICS,
                        help='RGB 相机至车体的安装外参 JSON 路径')
    parser.add_argument('--weights', type=Path, default=DEFAULT_WEIGHTS,
                        help='仓库格式的双分支模型权重路径')
    parser.add_argument('--fps', type=int, default=25, help='相机采集帧率，默认 25')
    parser.add_argument('--max-frame-age-ms', type=float, default=500,
                        help='感知结果有效帧龄上限（默认 500 毫秒），超时保留预览并标记 STALE，停用测距和预警')
    groups = (
        ('roi', '车辆和空间 ROI', SpatialROI, {
            'vehicle_width_m': '车辆有效总宽（米），与单侧余量同时指定以启用测量',
            'safety_margin_m': '车辆单侧安全余量（米），可为 0',
            'roi_x_min_m': '空间 ROI 前向起点（米，含端点）',
            'roi_x_max_m': '空间 ROI 前向终点（米，含端点）',
            'roi_width_m': '空间 ROI 横向总宽（米）',
        }),
        ('depth_range', 'RGB 光轴有效测距范围', DepthRange, {
            'min_depth_m': '最小有效深度（米，含端点）',
            'max_depth_m': '最大有效深度（米，含端点）',
        }),
        ('corridor', '走廊纵向连续性', CorridorConfig, {
            'target_band_width_m': '沿 Yv 等宽划分的目标带宽（米）',
            'max_observation_gap_m': '普通观测间距阈值（米）',
            'local_gap_m': '局部深度缺测的容错距离（米）',
            'max_single_gap_m': '相邻观测单次连接的距离上限（米）',
            'distance_adaptation_m_per_m2': '随前向距离平方增长的间距系数（1/米）',
            'depth_jump_threshold_m': '轴向深度突变基础阈值（米）',
            'height_deviation_m': '邻近观测的高度偏差容差（米）',
            'max_local_grade': '局部前向坡度上限（比例）',
            'max_semantic_hole_m': '局部语义误分的修复长度上限（米）',
            'max_total_gap_m': '每条测量带允许跨越的累计容错长度（米）',
            'min_gap_support_points': '缺口每端最少支持点数（含端点）',
            'max_normal_gap_fraction': 'NORMAL 允许的容错长度占比上限',
        }),
        ('nonpassable', '可靠非通行点邻域', NonpassableConfig, {
            'depth_neighbor_size': '深度一致性检查的窗口边长（像素，奇数）',
            'neighbor_stride_px': '邻域几何取样间隔（像素）',
            'min_depth_neighbor_support': '最少一致的几何邻点数',
            'min_nonpassable_support': '最少一致的非通行语义邻点数',
            'depth_consistency_threshold_m': '邻点轴向深度差的基础容差（米）',
            'depth_noise_m_per_m2': '随深度平方增长的邻点误差系数（1/米）',
            'max_neighbor_distance_m': '邻点的三维距离上限（米）',
        }),
        ('warning', '远端距离预警', LocalSpaceConfig, {
            'stop_distance_m': '停车预警距离（米）',
            'normal_distance_m': '正常与一级预警的分界距离（米）',
        }),
    )
    # 保持现有命令行参数名，默认值取自配置类。
    shared_names = {'depth_noise_m_per_m2', 'max_neighbor_distance_m'}
    for group_name, title, config_class, options in groups:
        argument_group = parser.add_argument_group(title)
        for name, description in options.items():
            option = f'{group_name}_{name}' if name in shared_names else name
            default = getattr(config_class, name, None)
            if default is not None:
                description += f'（默认 {default:g}）'
            argument_group.add_argument('--' + option.replace('_', '-'), dest=f'{group_name}_{name}',
                                        type=int if isinstance(default, int) else float,
                                        default=argparse.SUPPRESS, metavar=option.upper(), help=description)

    args = parser.parse_args(argv)
    if args.fps <= 0:
        parser.error('--fps 必须为正整数')
    if not np.isfinite(args.max_frame_age_ms) or args.max_frame_age_ms <= 0:
        parser.error('--max-frame-age-ms 必须为有限正数')
    values = vars(args)
    overrides = {
        group_name: {name: values[f'{group_name}_{name}']
                     for name in options if f'{group_name}_{name}' in values}
        for group_name, _, _, options in groups
    }
    if not any(overrides.values()):
        return args, None
    if not {'vehicle_width_m', 'safety_margin_m'} <= overrides['roi'].keys():
        parser.error('空间测量需要同时提供 --vehicle-width-m 和 --safety-margin-m')
    try:
        config = LocalSpaceConfig(
            **{name: config_class(**overrides[name]) for name, _, config_class, _ in groups if name != 'warning'},
            **overrides['warning'],
        )
    except ValueError as error:
        parser.error(str(error))
    return args, config


def main():
    args, config = _parse_args()
    try:
        if config is None:
            installation = None
            print('纯分割预览；提供 --vehicle-width-m 和 --safety-margin-m 可启用空间测量。', flush=True)
        else:
            installation = load_extrinsics(args.extrinsics)
            status = '已标定' if installation.calibrated else '未实车标定'
            print(f'安装外参 {args.extrinsics} | {status} ({installation.camera_frame}) | '
                  f'车体原点：{installation.vehicle_reference_origin}', flush=True)
        try:
            import depthai as dai
        except ImportError as error:
            raise RuntimeError('请在当前 Python 环境安装 DepthAI v3，例如 depthai==3.12.2') from error
        if dai.__version__.split('.', 1)[0] != '3':
            raise RuntimeError(f'需要 DepthAI v3，当前版本为 {dai.__version__}')

        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        # 复用仓库的严格加载器，按权重元数据重建双分支和融合模块，再进入 eval 模式。
        segmentor = SimpleSegmentor(args.weights, device=device, camera_wh=RGB_WH)
        if not isinstance(segmentor.model, DualBranchDeepLabV3Plus):
            raise ValueError('请选择四通道 RGB-D 双分支模型权重')
        print(f'推理设备 {device}，融合方式 {segmentor.fusion_type}，DepthAI {dai.__version__}', flush=True)
        run_camera(dai, segmentor, args.fps, args.max_frame_age_ms,
                   config=config, installation=installation)
    except KeyboardInterrupt:
        return 0
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        if config is not None:
            print(' | '.join(_preview_lines(0.0, None, 'UNKNOWN', True)), flush=True)
        print(f'运行失败：{error}', file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
