"""Checkpoint-backed inference for raw, pixel-aligned camera frames."""

from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from PIL import Image

from main import (available_models, build_model, fusion_config, get_preprocess_config,
                  get_transforms, load_checkpoint, read_model_checkpoint,
                  validate_checkpoint_classes)
from utils.preprocessing import get_geometry


DEPTH_ENCODINGS = ('odin1_z256', 'millimeters', 'meters')


def encode_depth_for_model(depth, encoding, scale):
    """Convert a single-channel Z image to the uint16 training representation."""
    if encoding not in DEPTH_ENCODINGS:
        raise ValueError('Choose a supported online depth encoding')
    expected_type = np.float32 if encoding == 'meters' else np.uint16
    if depth is None or depth.ndim != 2 or depth.dtype != expected_type:
        raise ValueError('%s requires a single-channel %s depth image' %
                         (encoding, np.dtype(expected_type)))
    source_scale = {'odin1_z256': 256.0, 'millimeters': 1000.0, 'meters': 1.0}[encoding]
    if encoding != 'meters' and scale == source_scale:
        return depth

    valid = (depth > 0) & np.isfinite(depth)
    values = depth[valid].astype(np.float64) * scale / source_scale
    if np.any(values >= 65536):
        raise ValueError('Depth exceeds the uint16 checkpoint encoding range')
    raw = np.zeros(depth.shape, dtype=np.uint16)
    raw[valid] = np.floor(values).astype(np.uint16)
    return raw


class SimpleSegmentor:
    """Reuse preprocessing and the strict loader for a checkpoint's dataset."""

    def __init__(self, ckpt_path, device=None, *, camera_wh=None):
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        checkpoint = read_model_checkpoint(ckpt_path)
        opts = SimpleNamespace(
            dataset=checkpoint.get('dataset', 'odin1'),
            model=checkpoint.get('model'),
            num_classes=validate_checkpoint_classes(checkpoint),
            input_channels=checkpoint.get('input_channels'),
            output_stride=checkpoint.get('output_stride'),
            separable_conv=checkpoint.get('separable_conv'),
        )
        if opts.model not in available_models() or opts.input_channels not in (3, 4):
            raise ValueError('Checkpoint must identify a supported ODIN1 model and input channel count')
        if opts.output_stride not in (8, 16) or type(opts.separable_conv) is not bool:
            raise ValueError('Checkpoint must specify output stride and separable convolution settings')

        vars(opts).update(fusion_config(opts, checkpoint))
        self.config = get_preprocess_config(opts.input_channels, dataset=opts.dataset)
        if camera_wh is not None and (opts.dataset not in ('segorfd', 'segoakdata')
                                      or camera_wh[::-1] not in (self.config.input_size_hw, self.config.source_size_hw)):
            raise ValueError(f'相机输入 {camera_wh} 需要匹配的 segorfd 或 segoakdata 权重')
        if opts.input_channels == 3 and checkpoint.get('preprocess_config') != self.config.to_dict():
            raise ValueError('Checkpoint preprocessing must match the current dataset configuration')
        self.model = build_model(opts, pretrained_backbone=False)
        load_checkpoint(ckpt_path, self.model, opts, self.config, checkpoint=checkpoint)
        self.model.to(self.device).eval()
        # 严格校验权重后再适配实时输入。相机已输出模型尺寸时沿用毫米直接转米；
        # 原始大图仍按数据集编码和缩放，保留 segorfd 的 1/256 m 量化。
        if camera_wh == self.config.input_size_hw[::-1]:
            self.config = replace(self.config, source_size_hw=self.config.input_size_hw,
                                  crop_size_hw=self.config.input_size_hw, depth_scale=1000.)
        _, self.preprocess = get_transforms(self.config)
        self.crop_box = tuple(get_geometry(self.config)['crop_box_ltrb'].tolist())
        self.output_wh = self.config.input_size_hw[::-1]
        self.requires_depth = opts.input_channels == 4
        self.num_classes = opts.num_classes
        self.model_name = opts.model
        self.fusion_type = getattr(opts, 'fusion_type', None)

    def prepare_input(self, bgr_img, depth=None, *, depth_encoding=None):
        """Return CPU CHW tensor using the same transform as offline validation."""
        if self.requires_depth:
            depth = encode_depth_for_model(depth, depth_encoding, self.config.depth_scale)
        rgb = Image.fromarray(cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB))
        tensor, _ = self.preprocess(rgb, depth=depth)
        return tensor

    @torch.inference_mode()
    def predict(self, bgr_img, depth=None, *, depth_encoding=None):
        image = self.prepare_input(bgr_img, depth, depth_encoding=depth_encoding)
        logits = self.model(image.unsqueeze(0).to(self.device))
        if logits.shape != (1, self.num_classes, *self.config.input_size_hw):
            raise ValueError('Model logits do not match the checkpoint input grid')
        return logits.argmax(dim=1)[0].to(torch.uint8).cpu().numpy()

    @torch.inference_mode()
    def warmup(self):
        if self.device.type == 'cuda':
            shape = (1, self.config.input_channels, *self.config.input_size_hw)
            self.model(torch.zeros(shape, device=self.device))
            torch.cuda.synchronize(self.device)

    def display_frame(self, bgr_img):
        """Display the same field of view as the output mask."""
        if bgr_img.shape[:2] != self.config.source_size_hw:
            raise ValueError('Expected RGB source HW %s, got %s' %
                             (self.config.source_size_hw, bgr_img.shape[:2]))
        left, top, right, bottom = self.crop_box
        return cv2.resize(bgr_img[top:bottom, left:right], self.output_wh, interpolation=cv2.INTER_LINEAR)
