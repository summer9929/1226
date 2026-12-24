"""在去畸变 RGB 像素网格上测量局部空间。坐标及距离均使用米。"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import IntEnum
import json
import math
from pathlib import Path

import numpy as np

from .geometry import camera_to_vehicle, pixels_to_camera


DEFAULT_EXTRINSICS = Path(__file__).with_name('camera_extrinsics.json')


@dataclass(frozen=True)
class CameraExtrinsics:
    """R_vc 和 t_vc_m 将指定 RGB 系的点变到车体系（前、左、上）。"""

    R_vc: np.ndarray
    t_vc_m: np.ndarray
    camera_frame: str
    vehicle_reference_origin: str
    camera_installation: str
    calibration_status: str

    def __post_init__(self):
        if self.camera_frame not in ('physical_rgb', 'rectified_rgb'):
            raise ValueError('camera_frame 应为 physical_rgb 或 rectified_rgb')
        if self.calibration_status not in ('calibrated', 'uncalibrated', 'nominal_unverified'):
            raise ValueError('calibration_status 应为 calibrated、uncalibrated 或 nominal_unverified')
        for description in (self.vehicle_reference_origin, self.camera_installation):
            if not isinstance(description, str) or not description.strip():
                raise ValueError('车体参考原点与安装位置均需要文字说明')
        if np.shape(self.R_vc) != (3, 3):
            raise ValueError('R_vc 必须是 3×3 旋转矩阵')
        if np.shape(self.t_vc_m) != (3,):
            raise ValueError('t_vc_m 必须是三个米制分量')
        # 复用几何模块的有限性、正交性及行列式检查。
        camera_to_vehicle([], self.R_vc, self.t_vc_m)
        for name in ('R_vc', 't_vc_m'):
            matrix = np.array(getattr(self, name), dtype=np.float64, copy=True)
            matrix.setflags(write=False)
            object.__setattr__(self, name, matrix)

    @property
    def calibrated(self):
        return self.calibration_status == 'calibrated'

    def for_rectified_rgb(self, rectified_to_physical_m=None) -> CameraExtrinsics:
        """复合 虚拟 RGB → 物理 CAM_A → 车体。输入齐次矩阵的平移单位为米。"""
        if self.camera_frame == 'rectified_rgb':
            if rectified_to_physical_m is not None:
                raise ValueError('外参已经针对去畸变 RGB，不能重复叠加帧变换')
            return self
        transform = np.asarray(rectified_to_physical_m)
        if (transform.shape != (4, 4) or transform.dtype.kind not in 'iuf'
                or not np.array_equal(transform[3], [0, 0, 0, 1])):
            raise ValueError('物理 RGB 外参需要虚拟 RGB 到物理 RGB 的 4×4 米制齐次矩阵')
        rotation, translation = transform[:3, :3], transform[:3, 3]
        camera_to_vehicle([], rotation, translation)
        return replace(self, camera_frame='rectified_rgb', R_vc=self.R_vc @ rotation,
                       t_vc_m=self.R_vc @ translation + self.t_vc_m)


def load_extrinsics(path=DEFAULT_EXTRINSICS) -> CameraExtrinsics:
    """读取安装配置。旧版文件中的 RGB 光心和 t_vc_m 对应物理 RGB 和米。"""
    with Path(path).open(encoding='utf-8-sig') as source:
        data = json.load(source)
    if not isinstance(data, dict) or data.get('translation_unit', 'm') != 'm':
        raise ValueError('外参配置须为 JSON 对象，t_vc_m 的单位须为 m')
    try:
        return CameraExtrinsics(data['R_vc'], data['t_vc_m'],
                                data.get('camera_frame', 'physical_rgb'),
                                data['vehicle_reference_origin'], data['camera_installation'],
                                data['calibration_status'])
    except KeyError as error:
        raise ValueError(f'外参配置缺少 {error.args[0]}') from error


def _finite_scalar(value, name):
    scalar = np.asarray(value)
    if scalar.ndim or scalar.dtype.kind not in 'iuf' or not np.isfinite(scalar):
        raise ValueError(f'{name} 应为有限实数')


@dataclass(frozen=True)
class DepthRange:
    """RGB 光轴测量范围（含端点）。默认仅排除 uint16 的缺测编码。"""

    min_depth_m: float = 0.001
    max_depth_m: float = 65.534

    def __post_init__(self):
        _finite_scalar(self.min_depth_m, 'min_depth_m')
        _finite_scalar(self.max_depth_m, 'max_depth_m')
        if not 0 < self.min_depth_m < self.max_depth_m <= 65.534:
            raise ValueError('有效测距范围应满足 0 < min_depth_m < max_depth_m ≤ 65.534')
        # 转到最近的毫米读数，再用原始米制比较决定是否纳入该读数。
        # 直接 ceil(min_m * 1000) 会受乘法舍入影响，可能误删恰在边界的毫米值。
        low = round(float(self.min_depth_m) * 1000)
        high = round(float(self.max_depth_m) * 1000)
        object.__setattr__(self, '_min_mm', low + int(np.float64(low / 1000) < self.min_depth_m))
        object.__setattr__(self, '_max_mm', high - int(np.float64(high / 1000) > self.max_depth_m))

    def valid(self, depth_mm):
        if depth_mm.dtype != np.uint16:
            raise ValueError('深度必须为 uint16 毫米值')
        return (depth_mm >= self._min_mm) & (depth_mm <= self._max_mm)


@dataclass(frozen=True)
class PixelObservations:
    """同一序号对应同一像素。语义与深度有效性独立，无空间观测时 XYZ 为 NaN。"""

    u: np.ndarray
    v: np.ndarray
    labels: np.ndarray
    depth_mm: np.ndarray
    valid_depth: np.ndarray
    camera_xyz_m: np.ndarray
    vehicle_xyz_m: np.ndarray
    calibration_status: str


def _measurement_grids(mask, rgb_z_mm, extrinsics):
    mask, rgb_z_mm = np.asarray(mask), np.asarray(rgb_z_mm)
    if mask.ndim != 2 or mask.shape != rgb_z_mm.shape or not mask.size:
        raise ValueError('掩码和深度图应为相同尺寸的非空二维网格')
    if mask.dtype != np.uint8 or rgb_z_mm.dtype != np.uint16:
        raise ValueError('需要 uint8 分割掩码及 uint16 RGB 光轴毫米深度图')
    if extrinsics.camera_frame != 'rectified_rgb':
        raise ValueError('反投影需要当前去畸变 RGB 帧对应的安装外参')
    return mask, rgb_z_mm


def project_pixels(mask, rgb_z_mm, K, extrinsics, u, v,
                   depth_range=DepthRange()) -> PixelObservations:
    """在原始分割和深度网格中按 (u, v) 顺序取样，仅反投影有观测的请求像素。"""
    mask, rgb_z_mm = _measurement_grids(mask, rgb_z_mm, extrinsics)

    u, v = np.asarray(u), np.asarray(v)
    if u.ndim != 1 or u.shape != v.shape:
        raise ValueError('u 和 v 必须是等长的一维整数像素坐标')
    for indices, limit in ((u, mask.shape[1]), (v, mask.shape[0])):
        if indices.dtype.kind not in 'iu' or np.any(indices < 0) or np.any(indices >= limit):
            raise ValueError('请求的像素坐标应为网格内的整数')
    labels, depth = mask[v, u], rgb_z_mm[v, u]
    if np.any(labels > 1):
        raise ValueError('测量像素的分割类别必须为 0 或 1')
    valid = depth_range.valid(depth)
    observed_camera = pixels_to_camera(u[valid], v[valid], depth[valid], K)
    camera = np.full((len(u), 3), np.nan, dtype=np.float32)
    vehicle = np.full_like(camera, np.nan)
    camera[valid] = observed_camera
    vehicle[valid] = camera_to_vehicle(observed_camera, extrinsics.R_vc, extrinsics.t_vc_m)
    return PixelObservations(u, v, labels, depth, valid, camera, vehicle,
                             extrinsics.calibration_status)


class RegionState(IntEnum):
    UNKNOWN = -1
    OUTSIDE = 0
    INSIDE = 1


@dataclass(frozen=True)
class RegionMembership:
    """与 PixelObservations 的像素顺序一致，两组结果各自保存三态。"""

    roi: np.ndarray
    corridor: np.ndarray


@dataclass(frozen=True)
class SpatialROI:
    """车体坐标系中的前向闭区间和横向总宽，安全余量为单侧。"""

    vehicle_width_m: float
    safety_margin_m: float
    roi_x_min_m: float = 0.
    roi_x_max_m: float = 10.
    roi_width_m: float = 6.

    def __post_init__(self):
        for name in ('vehicle_width_m', 'safety_margin_m', 'roi_x_min_m', 'roi_x_max_m', 'roi_width_m'):
            _finite_scalar(getattr(self, name), name)
        if min(self.vehicle_width_m, self.roi_width_m) <= 0:
            raise ValueError('车宽和 ROI 总宽度均须为正')
        if self.safety_margin_m < 0:
            raise ValueError('单侧安全余量不能为负')
        if not 0 <= self.roi_x_min_m < self.roi_x_max_m:
            raise ValueError('ROI 前向范围应满足 0 <= roi_x_min_m < roi_x_max_m')
        if (self.corridor_width_m > self.roi_width_m and
                not np.isclose(self.corridor_width_m, self.roi_width_m, atol=0., rtol=1e-12)):
            raise ValueError('ROI 总宽度不足以覆盖车宽加两侧安全余量')

    @property
    def corridor_width_m(self):
        return self.vehicle_width_m + 2 * self.safety_margin_m

    @property
    def corridor_y_bounds_m(self) -> tuple[float, float]:
        half_width_m = self.corridor_width_m / 2
        return -half_width_m, half_width_m

    def contains_vehicle_points(self, vehicle_xyz_m):
        """输入已观测的车体坐标，返回整体 ROI 和中心走廊的布尔掩码。"""
        forward, lateral = vehicle_xyz_m[:, :2].T
        lateral = np.abs(lateral)
        inside = ((forward >= self.roi_x_min_m) & (forward <= self.roi_x_max_m)
                  & (lateral <= self.roi_width_m / 2))
        return inside, inside & (lateral <= self.corridor_y_bounds_m[1])

    def classify(self, observations: PixelObservations) -> RegionMembership:
        """按车体前向和横向坐标筛选，缺测保持 UNKNOWN，垂向坐标不限。"""
        inside, corridor = self.contains_vehicle_points(observations.vehicle_xyz_m)
        roi_state = inside.astype(np.int8)
        corridor_state = corridor.astype(np.int8)
        roi_state[~observations.valid_depth] = RegionState.UNKNOWN
        corridor_state[~observations.valid_depth] = RegionState.UNKNOWN
        return RegionMembership(roi_state, corridor_state)


@dataclass(frozen=True)
class CorridorObservations:
    """走廊内的有效观测及类别计数，范围取决于调用方提供的已投影点集。"""

    points: PixelObservations
    passable_point_count: int
    candidate_nonpassable_point_count: int

    @property
    def valid_point_count(self) -> int:
        return self.points.u.size


def extract_driving_corridor(observations: PixelObservations, roi: SpatialROI) -> CorridorObservations:
    """从已投影点集中保留车头走廊内有效点及其原始像素、类别、深度和坐标。"""
    _, in_corridor = roi.contains_vehicle_points(observations.vehicle_xyz_m)
    keep = in_corridor & observations.valid_depth
    points = PixelObservations(
        u=observations.u[keep],
        v=observations.v[keep],
        labels=observations.labels[keep],
        depth_mm=observations.depth_mm[keep],
        valid_depth=observations.valid_depth[keep],
        camera_xyz_m=observations.camera_xyz_m[keep],
        vehicle_xyz_m=observations.vehicle_xyz_m[keep],
        calibration_status=observations.calibration_status,
    )
    passable_count = int(np.count_nonzero(points.labels == 1))
    return CorridorObservations(points, passable_count, points.u.size - passable_count)


@dataclass(frozen=True)
class NonpassableConfig:
    """RGB 网格上的邻域尺度及米制调试阈值。候选本身不计支持票。"""

    depth_neighbor_size: int = 7
    neighbor_stride_px: int = 3
    min_depth_neighbor_support: int = 2
    min_nonpassable_support: int = 1
    depth_consistency_threshold_m: float = .025
    depth_noise_m_per_m2: float = .002
    max_neighbor_distance_m: float = .10

    def __post_init__(self):
        for name in ('depth_neighbor_size', 'neighbor_stride_px',
                     'min_depth_neighbor_support', 'min_nonpassable_support'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise ValueError(f'{name} 应为整数')
        radius = int(self.depth_neighbor_size) // 2
        if radius < 1 or self.depth_neighbor_size % 2 != 1:
            raise ValueError('depth_neighbor_size 应为不小于 3 的奇数')
        if not 1 <= self.neighbor_stride_px <= radius:
            raise ValueError('neighbor_stride_px 应在 1 到邻域半径之间')
        grid_count = (2 * (radius // int(self.neighbor_stride_px)) + 1) ** 2 - 1
        if not 1 <= self.min_depth_neighbor_support <= grid_count:
            raise ValueError('min_depth_neighbor_support 超出稀疏几何邻点数量')
        semantic_count = grid_count + (8 if self.neighbor_stride_px > 1 else 0)
        if not 0 <= self.min_nonpassable_support <= semantic_count:
            raise ValueError('min_nonpassable_support 超出可用语义邻点数量')
        for name in ('depth_consistency_threshold_m', 'depth_noise_m_per_m2',
                     'max_neighbor_distance_m'):
            value = getattr(self, name)
            _finite_scalar(value, name)
            if value < 0:
                raise ValueError(f'{name} 不能为负数')


def _supported_nonpassable(mask, rgb_z_mm, K, depth_range, u, v, camera_xyz_m, config, *, neighbor_label=0):
    """对一批有效观测检验局部几何及指定类别的支持，返回同序布尔数组。

    几何证据采用中心以外的间隔网格，以减弱配准深度像素间的相关性。
    语义另可使用紧邻像素，避免远侧稀疏样本的标签抹掉小块非通行区域。
    """
    height, width = mask.shape
    intrinsic = np.asarray(K)
    fx, skew = float(intrinsic[0, 0]), float(intrinsic[0, 1])
    fy = float(intrinsic[1, 1])
    x, y, z = camera_xyz_m.T
    ray_x, ray_y = x / z, y / z

    def consistent_neighbors(du, dv, pending, *, semantic_only=False):
        # 只统计落入图像的实际邻点；不对边界做复制填充。
        inside = pending & (u >= -du) & (u < width - du) & (v >= -dv) & (v < height - dv)
        idx = np.flatnonzero(inside)
        nu, nv = u[idx] + du, v[idx] + dv
        if semantic_only:
            keep = mask[nv, nu] == neighbor_label
            idx, nu, nv = idx[keep], nu[keep], nv[keep]
        raw = rgb_z_mm[nv, nu]
        neighbor_z = raw.astype(np.float32) / 1000.
        local_z = np.minimum(z[idx], neighbor_z)
        z_limit = config.depth_consistency_threshold_m + config.depth_noise_m_per_m2 * local_z**2
        dz = neighbor_z - z[idx]
        # 两条完整针孔射线的方向差只依赖像素偏移。直接求 ΔPc，刚体变换保持三维距离。
        dy_ray = dv / fy
        dx_ray = (du - skew * dy_ray) / fx
        dx = ray_x[idx] * dz + dx_ray * neighbor_z
        dy = ray_y[idx] * dz + dy_ray * neighbor_z
        footprint = local_z * np.hypot(dx_ray, dy_ray)
        space_limit = np.minimum(config.max_neighbor_distance_m, footprint + z_limit)
        valid = (depth_range.valid(raw) & (np.abs(dz) <= z_limit)
                 & (dx**2 + dy**2 + dz**2 <= space_limit**2))
        return idx[valid]

    geometry_votes = np.zeros(u.size, dtype=np.intp)
    # 纯几何阻断只需要深度邻点，不分配语义票数或读取邻点类别。
    required_semantic = config.min_nonpassable_support
    if required_semantic:
        semantic_votes = np.zeros_like(geometry_votes)
    stride = int(config.neighbor_stride_px)
    radius = int(config.depth_neighbor_size) // 2
    rx, ry = min(radius, width - 1) // stride, min(radius, height - 1) // stride
    for iy in range(-ry, ry + 1):
        for ix in range(-rx, rx + 1):
            if ix == 0 and iy == 0:
                continue
            pending = geometry_votes < config.min_depth_neighbor_support
            if required_semantic:
                pending |= semantic_votes < required_semantic
            if not pending.any():
                return ~pending
            du, dv = ix * stride, iy * stride
            matched = consistent_neighbors(du, dv, pending)
            geometry_votes[matched] += 1
            if required_semantic:
                semantic_votes[matched] += mask[v[matched] + dv, u[matched] + du] == neighbor_label

    geometric = geometry_votes >= config.min_depth_neighbor_support
    if not required_semantic:
        return geometric
    if stride > 1:
        # 稀疏格未包含紧邻的 8 个位置。它们只补充语义支持，不能增加几何票数。
        for dv in (-1, 0, 1):
            for du in (-1, 0, 1):
                if du == 0 and dv == 0:
                    continue
                pending = geometric & (semantic_votes < required_semantic)
                if not pending.any():
                    return geometric
                matched = consistent_neighbors(du, dv, pending, semantic_only=True)
                semantic_votes[matched] += 1
    return geometric & (semantic_votes >= required_semantic)


@dataclass(frozen=True)
class CorridorConfig:
    """分带及纵向连续性阈值。距离和高度单位为米。"""

    target_band_width_m: float = .2
    max_observation_gap_m: float = .1
    local_gap_m: float = .3
    max_single_gap_m: float = .5
    distance_adaptation_m_per_m2: float = .01
    depth_jump_threshold_m: float = .15
    height_deviation_m: float = .12
    max_local_grade: float = .25
    max_semantic_hole_m: float = .05
    max_total_gap_m: float = .6
    min_gap_support_points: int = 2
    max_normal_gap_fraction: float = .15

    def __post_init__(self):
        for name in ('target_band_width_m', 'max_observation_gap_m', 'local_gap_m',
                     'max_single_gap_m', 'distance_adaptation_m_per_m2', 'depth_jump_threshold_m',
                     'height_deviation_m', 'max_local_grade', 'max_semantic_hole_m',
                     'max_total_gap_m', 'max_normal_gap_fraction'):
            value = getattr(self, name)
            _finite_scalar(value, name)
            if value < 0:
                raise ValueError(f'{name} 不能为负数')
        if not 0 < self.max_observation_gap_m <= self.local_gap_m <= self.max_single_gap_m:
            raise ValueError('间距须满足 0 < 普通间距 ≤ 局部缺口距离 ≤ 单个缺口上限')
        if min(self.target_band_width_m, self.depth_jump_threshold_m, self.height_deviation_m) <= 0:
            raise ValueError('带宽、深度突变和高度偏差阈值须为正数')
        if self.max_normal_gap_fraction >= 1:
            raise ValueError('NORMAL 的容错距离占比上限须小于 1')
        if not isinstance(self.min_gap_support_points, (int, np.integer)) or self.min_gap_support_points < 2:
            raise ValueError('缺口每端至少需要两个支持点（含端点本身）')

    def band_edges(self, roi: SpatialROI) -> np.ndarray:
        count = math.ceil(roi.corridor_width_m / self.target_band_width_m)
        return np.linspace(*roi.corridor_y_bounds_m, count + 1, dtype=np.float32)


@dataclass(frozen=True)
class LocalSpaceConfig:
    roi: SpatialROI
    depth_range: DepthRange = field(default_factory=DepthRange)
    corridor: CorridorConfig = field(default_factory=CorridorConfig)
    nonpassable: NonpassableConfig = field(default_factory=NonpassableConfig)
    stop_distance_m: float = 3.
    normal_distance_m: float = 5.
    _geometry_support: NonpassableConfig = field(init=False, repr=False)
    _gap_support: NonpassableConfig = field(init=False, repr=False)

    def __post_init__(self):
        _finite_scalar(self.stop_distance_m, 'stop_distance_m')
        _finite_scalar(self.normal_distance_m, 'normal_distance_m')
        if not 0 < self.stop_distance_m < self.normal_distance_m:
            raise ValueError('预警阈值须满足 0 < 停车距离 < 正常距离')
        gap_neighbors = self.corridor.min_gap_support_points - 1
        object.__setattr__(self, '_geometry_support', replace(self.nonpassable, min_nonpassable_support=0))
        object.__setattr__(self, '_gap_support', replace(
            self.nonpassable, min_nonpassable_support=gap_neighbors,
            min_depth_neighbor_support=max(gap_neighbors, self.nonpassable.min_depth_neighbor_support),
        ))


@dataclass(frozen=True)
class LocalSpaceResult:
    """车体坐标原点起算的共同可通行远端及预警状态。"""
    end_m: float | None
    warning_state: str


def _band_indices(lateral, band_edges):
    # 内部边界归较大编号的带，外侧闭边界归末带。
    indices = np.searchsorted(band_edges, lateral, side='right') - 1
    return np.minimum(indices, band_edges.size - 2, out=indices)


def _without_isolated_depth(mask, depth, config):
    """四邻域均支持同一 ROAD 表面时，把孤立异深像素作为缺测。"""
    center = depth[1:-1, 1:-1]
    neighbors = (depth[:-2, 1:-1], depth[2:, 1:-1], depth[1:-1, :-2], depth[1:-1, 2:])
    low = np.minimum(np.minimum(neighbors[0], neighbors[1]), np.minimum(neighbors[2], neighbors[3]))
    high = np.maximum(np.maximum(neighbors[0], neighbors[1]), np.maximum(neighbors[2], neighbors[3]))
    jump_base_mm = config.corridor.depth_jump_threshold_m * 1000.
    outside = ((low.astype(np.int32) - center > jump_base_mm)
               | (center.astype(np.int32) - high > jump_base_mm))
    row, col = np.nonzero(outside & (mask[1:-1, 1:-1] == 1))
    if not row.size:
        return depth

    low, high, center = low[row, col], high[row, col], center[row, col]
    row, col = row + 1, col + 1
    nearby_z = low.astype(np.float32) / 1000.
    noise = config.nonpassable.depth_noise_m_per_m2 * nearby_z**2
    # 极值来自两个邻点，各自有一份深度误差预算。
    consistency_mm = 2000. * (config.nonpassable.depth_consistency_threshold_m + noise)
    jump_mm = jump_base_mm + 1000. * noise
    center_mm = center.astype(np.float32)
    road = (mask[row - 1, col] & mask[row + 1, col] & mask[row, col - 1] & mask[row, col + 1]) == 1
    isolated = (road & config.depth_range.valid(center) & config.depth_range.valid(low)
                & config.depth_range.valid(high) & ((high - low) <= consistency_mm)
                & ((center_mm < low - jump_mm) | (center_mm > high + jump_mm)))
    if isolated.any():
        depth = depth.copy()
        depth[row[isolated], col[isolated]] = 0
    return depth


def _geometry_blockers(mask, depth, K, extrinsics, config, u, v, camera, vehicle, lateral_limit):
    """确认同一视线附近的较近抬高表面，两侧都须有一致的深度邻点。"""
    corridor = config.corridor
    stride = config.nonpassable.neighbor_stride_px
    above = v - stride
    idx = np.flatnonzero(above >= 0)
    behind_depth = depth[above[idx], u[idx]]
    depth_drop = behind_depth.astype(np.float32) / 1000. - camera[idx, 2]
    depth_limit = corridor.depth_jump_threshold_m + config.nonpassable.depth_noise_m_per_m2 * camera[idx, 2]**2
    keep = config.depth_range.valid(behind_depth) & (depth_drop > depth_limit)
    idx = idx[keep]
    if not idx.size:
        return idx

    behind_camera = pixels_to_camera(u[idx], above[idx], behind_depth[keep], K)
    behind_vehicle = camera_to_vehicle(behind_camera, extrinsics.R_vc, extrinsics.t_vc_m)
    dx, dy, dz = (behind_vehicle - vehicle[idx]).T
    keep = ((dx > 0) & (np.abs(dy) <= lateral_limit)
            & (-dz > corridor.height_deviation_m + corridor.max_local_grade * dx))
    idx = idx[keep]
    if not idx.size:
        return idx

    supported = _supported_nonpassable(
        mask, depth, K, config.depth_range, np.tile(u[idx], 2), np.r_[v[idx], above[idx]],
        np.concatenate((camera[idx], behind_camera[keep])), config._geometry_support,
    )
    return idx[supported[:idx.size] & supported[idx.size:]]


def _measure_frame(mask, depth, K, extrinsics, config, band_edges, semantic_candidates):
    """反投影原始观测，保留 ROAD 点及各测量带最近的可靠阻断点。"""
    K = np.asarray(K)
    road_batches = []
    blocked = np.full(band_edges.size - 1, np.inf, dtype=np.float32)
    rows_per_batch = max(1, 32768 // mask.shape[1])
    lateral_limit = np.diff(band_edges).max()
    for top in range(0, mask.shape[0], rows_per_batch):
        v, u = np.nonzero(config.depth_range.valid(depth[top:top + rows_per_batch]))
        if not u.size:
            continue
        v += top
        camera = pixels_to_camera(u, v, depth[v, u], K)
        vehicle = camera_to_vehicle(camera, extrinsics.R_vc, extrinsics.t_vc_m)
        _, in_corridor = config.roi.contains_vehicle_points(vehicle)
        camera, vehicle, u, v = camera[in_corridor], vehicle[in_corridor], u[in_corridor], v[in_corridor]
        bands = _band_indices(vehicle[:, 1], band_edges)
        road = mask[v, u] == 1
        # 仅限制语义阻断。孤立预测不改判为路面，独立的几何阻断仍检查这些点。
        nonroad = np.flatnonzero((~road) & semantic_candidates[v, u])
        if nonroad.size:
            supported = _supported_nonpassable(
                mask, depth, K, config.depth_range, u[nonroad], v[nonroad], camera[nonroad], config.nonpassable,
            )
            idx = nonroad[supported]
            np.minimum.at(blocked, bands[idx], vehicle[idx, 0])

        candidates = np.flatnonzero(vehicle[:, 0] < blocked[bands])
        idx = candidates[_geometry_blockers(
            mask, depth, K, extrinsics, config, u[candidates], v[candidates],
            camera[candidates], vehicle[candidates], lateral_limit,
        )]
        np.minimum.at(blocked, bands[idx], vehicle[idx, 0])
        if road.any():
            road_batches.append((vehicle[road], u[road], v[road], bands[road]))
    return road_batches, blocked


def _continuity_links(points, u, v, mask, depth, K, config):
    """判断相邻实测点能否相连，并记录每次连接使用的纵向容错距离。"""
    corridor = config.corridor
    forward = points[:, 0]
    gap = np.diff(forward)
    dz = np.abs(np.diff(points[:, 2]))
    du, dv = np.diff(u), np.diff(v)
    pixel_steps = np.maximum(np.abs(du), np.abs(dv))
    base_end = np.nextafter(forward[:-1] + corridor.max_observation_gap_m, np.float32(np.inf))
    sparse = forward[1:] > base_end
    adaptive_limit = corridor.max_observation_gap_m + corridor.distance_adaptation_m_per_m2 * forward[:-1]**2
    cap_end = np.nextafter(forward[:-1] + corridor.max_single_gap_m, np.float32(np.inf))
    allowed = (forward[1:] <= cap_end) & (dz <= corridor.height_deviation_m + corridor.max_local_grade * gap)
    estimated = np.zeros_like(sparse)
    local_end = np.nextafter(forward[:-1] + corridor.local_gap_m, np.float32(np.inf))

    inspect = np.flatnonzero(allowed & (pixel_steps > 1))
    z_m = depth[v, u].astype(np.float32) / 1000.
    # 检查端点间真实像素。线段的相机 Z 按逆深度插值，仅用于核对证据。
    for start in range(0, inspect.size, 256):
        idx = inspect[start:start + 256]
        steps = pixel_steps[idx]
        counts = steps - 1
        links = np.repeat(np.arange(idx.size), counts)
        offsets = np.cumsum(counts) - counts
        t = (np.arange(links.size) - offsets[links] + 1) / steps[links]
        parent = idx[links]
        cols = np.rint(u[parent] + t * du[parent]).astype(np.intp)
        rows = np.rint(v[parent] + t * dv[parent]).astype(np.intp)
        raw = depth[rows, cols]
        valid = config.depth_range.valid(raw)
        semantic_hole = mask[rows, cols] == 0
        expected = 1. / ((1. - t) / z_m[parent] + t / z_m[parent + 1])
        limit = corridor.depth_jump_threshold_m + config.nonpassable.depth_noise_m_per_m2 * expected**2
        conflicting_depth = valid & (np.abs(raw / 1000. - expected) > limit)
        conflict = np.bincount(links[conflicting_depth | (~valid & semantic_hole)], minlength=idx.size) > 0
        missing = np.bincount(links[~valid], minlength=idx.size) > 0
        semantic_samples = np.bincount(links[semantic_hole], minlength=idx.size)
        repair = semantic_samples > 0
        repaired = idx[repair]
        repair_length = np.linalg.norm(points[repaired + 1] - points[repaired], axis=1)
        repair_length *= semantic_samples[repair] / steps[repair]
        allowed[idx] &= ~conflict
        allowed[repaired] &= repair_length <= corridor.max_semantic_hole_m
        estimated[idx] = missing | repair

    # 远处真实采样允许自适应间距。缺深度或修补语义时，使用局部缺口上限并计入累计长度。
    uncertain = sparse | estimated
    adaptive_end = np.nextafter(forward[:-1] + adaptive_limit, np.float32(np.inf))
    allowed &= (~uncertain | (forward[1:] <= np.where(estimated, local_end, adaptive_end)))
    candidates = np.flatnonzero(uncertain & allowed)
    if candidates.size:
        endpoints, back = np.unique(np.r_[candidates, candidates + 1], return_inverse=True)
        cols, rows = u[endpoints], v[endpoints]
        camera = pixels_to_camera(cols, rows, depth[rows, cols], K)
        support = _supported_nonpassable(
            mask, depth, K, config.depth_range, cols, rows, camera, config._gap_support, neighbor_label=1,
        )
        allowed[candidates] &= support[back[:candidates.size]] & support[back[candidates.size:]]
    return allowed, np.where(estimated, gap, 0.)


def _corridor_end(road_batches, blocked, band_edges, mask, depth, K, config):
    """每带只取从近端开始的一段，缺测带或无共同区间时返回未知。"""
    if not road_batches:
        return None, False
    points, u, v, bands = (np.concatenate(column) for column in zip(*road_batches))
    forward, lateral = points[:, :2].T
    eligible = np.flatnonzero(forward < blocked[bands])
    if not eligible.size:
        return None, False
    order = eligible[np.lexsort((forward[eligible], bands[eligible]))]
    # 同一带同一 X 只保留最靠带中心的像素，不把重合的 X 当作纵向支撑。
    sorted_bands, sorted_x = bands[order], forward[order]
    groups = np.flatnonzero(np.r_[True, (np.diff(sorted_bands) != 0) | (np.diff(sorted_x) != 0)])
    if groups.size < order.size:
        centers = (band_edges[:-1] + band_edges[1:]) * .5
        error = np.abs(lateral[order] - centers[sorted_bands])
        minima = np.minimum.reduceat(error, groups)
        best = np.flatnonzero(error == np.repeat(minima, np.diff(groups, append=order.size)))
        order = order[best[np.searchsorted(best, groups)]]
    boundaries = np.searchsorted(bands[order], np.arange(blocked.size + 1))
    if np.any(np.diff(boundaries) < 2):
        return None, False

    common_near = -np.inf
    common_end = np.inf
    normal_supported = True
    normal_at = np.float32(config.normal_distance_m)
    stop_at = np.float32(config.stop_distance_m)
    budget = np.nextafter(np.float32(config.corridor.max_total_gap_m), np.float32(np.inf))
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        idx = order[start:stop]
        x = forward[idx]
        allowed, gaps = _continuity_links(points[idx], u[idx], v[idx], mask, depth, K, config)
        exhausted = np.cumsum(gaps, dtype=np.float64) > budget
        breaks = np.flatnonzero(~allowed | exhausted)
        last = int(breaks[0]) if breaks.size else x.size - 1
        if last == 0:
            return None, False
        common_near = max(common_near, x[0])
        common_end = min(common_end, x[last])
        # 正常阈值必须位于有实测支持的连接上。较近的短缺口仍受观测覆盖比例约束。
        limit_index = np.searchsorted(x[:last + 1], normal_at)
        normal_supported &= (
            x[0] <= stop_at and limit_index <= last
            and (x[limit_index] == normal_at or gaps[limit_index - 1] == 0)
            and gaps[:limit_index].sum(dtype=np.float64)
            <= config.corridor.max_normal_gap_fraction * (normal_at - x[0])
        )
    if common_end <= common_near:
        return None, False
    return float(common_end), normal_supported


def perceive_local_space(rgb_z_mm, mask, K, config: LocalSpaceConfig, *,
                         extrinsics: CameraExtrinsics, semantic_candidates=None) -> LocalSpaceResult:
    """计算共同可通行远端。可传入由模型网格筛选并恢复到深度网格的语义阻断候选。"""
    mask, depth = _measurement_grids(mask, rgb_z_mm, extrinsics)
    if mask.max() > 1:
        raise ValueError('分割掩码只能包含类别 0 和 1')
    if semantic_candidates is None:
        semantic_candidates = mask == 0
    elif semantic_candidates.shape != mask.shape:
        raise ValueError('语义阻断候选与分割掩码应位于同一像素网格')
    depth = _without_isolated_depth(mask, depth, config)
    band_edges = config.corridor.band_edges(config.roi)
    road, blocked = _measure_frame(mask, depth, K, extrinsics, config, band_edges, semantic_candidates)
    end, normal_supported = _corridor_end(road, blocked, band_edges, mask, depth, K, config)
    stop_at, normal_at = np.float32(config.stop_distance_m), np.float32(config.normal_distance_m)
    if np.any(blocked < stop_at) or (end is not None and end < stop_at):
        state = 'STOP_REQUEST'
    elif end is None:
        state = 'UNKNOWN'
    elif end < normal_at:
        state = 'WARNING'
    else:
        state = 'NORMAL' if normal_supported else 'UNKNOWN'
    return LocalSpaceResult(end, state)
