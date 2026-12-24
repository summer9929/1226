"""OAK-D 像素反投影、刚体变换及姿态调平。"""

import numpy as np
from numpy.typing import ArrayLike, NDArray


_LEVEL_CAMERA_TO_VEHICLE = np.array(                                    #相机坐标系到车辆坐标系的旋转矩阵
    [[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=np.float32
)


def _finite_array(values: ArrayLike, name: str) -> NDArray[np.float32]:
    array = np.asarray(values)
    if array.dtype.kind not in 'iuf':
        raise ValueError(f'{name} 必须为实数')
    array = array.astype(np.float32, copy=False)
    if not np.isfinite(array).all():
        raise ValueError(f'{name} 包含非有限值或超出 float32 范围')
    return array


def _points_array(values: ArrayLike, name: str) -> NDArray[np.float32]:
    points = _finite_array(values, name)
    if points.shape == (0,):
        return points.reshape(0, 3)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f'{name} 应为 (N, 3)，实际为 {points.shape}')
    return points


def pixels_to_camera(                                                       # 二维像素坐标到三维相机坐标的转换
    u: ArrayLike, v: ArrayLike, depth_mm: ArrayLike, K: ArrayLike
) -> NDArray[np.float32]:
    """将 N 个去畸变像素及轴向深度（毫米）反投影为 (N, 3) 相机坐标（米）。

    u 为列，v 为行。三个一维数组按相同顺序对应，返回点保持该顺序。
    K 属于当前像素网格，depth_mm 必须沿同一相机的光轴测量。
    对 RGB 网格求 RGB 坐标时，应传入 RGB 光轴 Z。调用方应先剔除无效深度。
    """
    cols = _finite_array(u, 'u')
    rows = _finite_array(v, 'v')
    depths = _finite_array(depth_mm, 'depth_mm')
    if cols.ndim != 1 or rows.shape != cols.shape or depths.shape != cols.shape:
        raise ValueError('u、v、depth_mm 必须是等长的一维数组')
    if np.any(depths <= 0) or np.any(depths == 65535):
        raise ValueError('depth_mm 必须为有效的正毫米深度，65535 为无效值')

    intrinsic = _finite_array(K, 'K')
    if intrinsic.shape != (3, 3):
        raise ValueError('K 应为 3×3 针孔内参矩阵')
    fx, skew, cx = intrinsic[0]
    fy, cy = intrinsic[1, 1:]
    if fx <= 0 or fy <= 0:
        raise ValueError('K 的焦距 fx、fy 必须大于 0')
    if intrinsic[1, 0] != 0 or not np.array_equal(intrinsic[2], [0, 0, 1]):
        raise ValueError('K 应为上三角针孔内参，最后一行为 [0, 0, 1]')

    # 针孔方程 v = fy * Y/Z + cy，u = fx * X/Z + skew * Y/Z + cx。
    z_m = depths / 1000.0
    y_ray = (rows - cy) / fy
    x_ray = (cols - cx - skew * y_ray) / fx
    return np.column_stack((x_ray * z_m, y_ray * z_m, z_m))


def leveled_camera_to_vehicle(up_rgb: ArrayLike) -> NDArray[np.float32]:
    """用 RGB 相机坐标中的重力反方向构造相机到调平车辆的旋转矩阵。

    车辆 X 为 RGB 光轴在水平面上的投影，Y 向左，Z 向上。相机近乎
    竖直时无法稳定地从光轴确定车辆前向。相机光心位置和安装高度另行处理。
    """
    up = _finite_array(up_rgb, 'up_rgb')
    if up.shape != (3,):
        raise ValueError('up_rgb 应为三个分量的方向向量')
    scale = np.max(np.abs(up))
    if scale == 0:
        raise ValueError('up_rgb 不能为零向量')
    # 先缩放再归一化，避免长度很小或很大的向量造成平方下溢或上溢。
    up = up / scale
    up /= np.linalg.norm(up)

    # up 与光轴叉乘得到左向。再次叉乘等价于取光轴的水平投影，
    # 可避免直接减去垂直分量时在接近竖直的情况下损失精度。
    left = np.cross(up, _LEVEL_CAMERA_TO_VEHICLE[0])
    horizontal_length = np.linalg.norm(left)
    if horizontal_length <= 1e-3:
        raise ValueError('RGB 光轴接近竖直，无法由重力方向确定水平前向')
    left /= horizontal_length
    forward = np.cross(left, up)
    return np.stack((forward, left, up))


def camera_to_vehicle(
    points_camera: ArrayLike, R: ArrayLike | None = None, t: ArrayLike | None = None
) -> NDArray[np.float32]:
    """按 P_vehicle = R @ P_camera + t 变换点集。输入和输出均为 (N, 3)，单位米。

    相机轴为右、下、前，车辆轴为前、左、上。默认水平同向安装且两原点重合。
    自定义 R 为完整的相机到车辆旋转，t 为相机光心在车辆系中的位置（米）。
    """
    points = _points_array(points_camera, 'points_camera')
    rotation = _LEVEL_CAMERA_TO_VEHICLE
    if R is not None:
        rotation = _finite_array(R, 'R')
        if rotation.shape != (3, 3):
            raise ValueError('R 应为 3×3 旋转矩阵')
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5, rtol=0):
            raise ValueError('R 的轴必须相互正交且长度为 1')
        if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5, rtol=0):
            raise ValueError('R 的行列式必须为 +1')

    # 每一行是一个点，右乘 R 的转置等价于对每个列向量左乘 R。
    vehicle = points @ rotation.T               #自定义旋转矩阵和平移向量
    if t is not None:
        translation = _finite_array(t, 't')
        if translation.shape not in ((3,), (3, 1), (1, 3)):
            raise ValueError('t 应为包含三个米制坐标的向量')
        vehicle += translation.reshape(3)
    return vehicle
