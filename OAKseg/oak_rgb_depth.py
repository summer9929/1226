"""将 ImageAlign 保留的双目轴向深度换算至已配准的 RGB 像素射线上。"""

from __future__ import annotations

from types import ModuleType
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from depthai import ImgFrame, ImgTransformation


class RgbDepthGeometry:
    """为三维检测提供 RGB 轴向毫米 Z 和 RGB 内参，缓存当前标定对应的射线系数。"""

    def __init__(self, dai: ModuleType) -> None:
        self._dai = dai
        self._rgb_transform = None
        self._source_transform = None
        self._intrinsic = None
        self._scale = None
        self._offset_mm = 0.0

    def _update(self, rgb: ImgTransformation, source: ImgTransformation) -> None:
        """标定变化时重新计算。外参按 P_rgb = R @ P_source + t 定义。"""
        if (rgb.getDistortionModel() != self._dai.CameraModel.Perspective
                or np.any(rgb.getDistortionCoefficients())):
            raise ValueError('三维检测需要去畸变的 RGB 针孔帧')
        K = np.asarray(rgb.getIntrinsicMatrix(), dtype=np.float64)
        if (K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0
                or K[1, 0] != 0 or not np.array_equal(K[2], [0, 0, 1])):
            raise ValueError('RGB 帧的针孔内参无效')
        source_extrinsics, rgb_extrinsics = source.getExtrinsics(), rgb.getExtrinsics()
        if (not source_extrinsics.hasValidRotationMatrix() or not rgb_extrinsics.hasValidRotationMatrix()
                or not source_extrinsics.hasCompatibleCoordinateSystem(rgb_extrinsics)):
            raise ValueError('双目源帧和 RGB 帧缺少共用参考系的有效外参')
        transform = np.asarray(source.getExtrinsicsTransformationMatrixTo(
            rgb, False, self._dai.LengthUnit.MILLIMETER), dtype=np.float64)
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise ValueError('双目源帧到 RGB 的毫米外参无效')

        # 在 RGB 坐标系中，固定源深度的平面法向量是源 Z 轴 a = R[:, 2]。
        # RGB 射线上的点满足 P_rgb = Z_rgb * K^-1 @ [u,v,1]，
        # 又有 a·(P_rgb - t) = Z_source，联立即可求得 Z_rgb。
        axis = transform[:3, 2]
        offset_mm = float(axis @ transform[:3, 3])
        scale = None
        if not np.array_equal(axis, [0, 0, 1]) or offset_mm != 0.0:
            coeff = np.linalg.solve(K.T, axis)
            width, height = rgb.getSize()
            v, u = np.ogrid[:height, :width]
            denominator = coeff[0] * u + coeff[1] * v + coeff[2]
            # 与平面平行的射线不能确定交点，其系数设为 0，输出时归为缺测。
            scale = np.zeros((height, width), dtype=np.float32)
            np.divide(1.0, denominator, out=scale, where=np.abs(denominator) > 1e-8)
        K.setflags(write=False)
        self._intrinsic, self._scale, self._offset_mm = K, scale, offset_mm
        self._rgb_transform, self._source_transform = rgb, source

    def convert(
        self, rgb_frame: ImgFrame, aligned_frame: ImgFrame, source_frame: ImgFrame,
        aligned_mm: NDArray[np.uint16],
    ) -> tuple[NDArray[np.uint16], NDArray[np.float64]]:
        """接收同一组 RGB、主机 ImageAlign 输出及 passthroughInput，返回 (rgb_z_mm, K)。

        StereoDepth 必须配置 MILLIMETER。调用沿用 ImageAlign 的像素对应关系。
        对具有相同 Z 定义的坐标系直接返回输入数组，其余情况生成新的 uint16 深度图。
        """
        width, height = rgb_frame.getWidth(), rgb_frame.getHeight()
        if (aligned_mm.shape != (height, width) or aligned_mm.dtype != np.uint16
                or (aligned_frame.getWidth(), aligned_frame.getHeight()) != (width, height)):
            raise ValueError('ImageAlign 深度图需要与 RGB 同尺寸的 uint16 网格')
        raw16 = self._dai.ImgFrame.Type.RAW16
        if aligned_frame.getType() != raw16 or source_frame.getType() != raw16:
            raise ValueError('ImageAlign 输出和双目源帧都应为 RAW16')
        if (source_frame.getSequenceNum() != aligned_frame.getSequenceNum()
                or source_frame.getTimestamp() != aligned_frame.getTimestamp()):
            raise ValueError('ImageAlign 输出与双目源帧的序号或时间戳不匹配')
        if (rgb_frame.getInstanceNum() != aligned_frame.getInstanceNum()
                or source_frame.getInstanceNum() == rgb_frame.getInstanceNum()):
            raise ValueError('RGB、对齐深度和双目源帧的相机标识不匹配')
        rgb = rgb_frame.getTransformation()
        source = source_frame.getTransformation()
        aligned = aligned_frame.getTransformation()
        if (not rgb.isValid() or rgb.getSize() != (width, height)
                or not source.isValid() or source.getSize() != (source_frame.getWidth(), source_frame.getHeight())
                or not aligned.isEqualTransformation(rgb)):
            raise ValueError('帧尺寸或变换元数据不一致，请检查去畸变和对齐目标')
        if (self._rgb_transform is None or not rgb.isEqualTransformation(self._rgb_transform)
                or not source.isEqualTransformation(self._source_transform)):
            self._update(rgb, source)
        if self._scale is None:
            return aligned_mm, self._intrinsic

        corrected = aligned_mm.astype(np.float32)
        corrected += self._offset_mm
        corrected *= self._scale
        np.rint(corrected, out=corrected)
        invalid = (aligned_mm == 0) | ~(np.isfinite(corrected) & (corrected >= 1) & (corrected < 65535))
        corrected[invalid] = 0
        corrected[aligned_mm == 65535] = 65535
        return corrected.astype(np.uint16), self._intrinsic
