"""High-level RGB/Depth fusion with channel and optional spatial attention."""

import torch
from torch import nn

from .attention import SEBlock


_ADD_ABLATIONS = ('ablation_b', 'ablation_c', 'ablation_d', 'ablation_e')
_SE_ABLATIONS = ('ablation_h1', 'ablation_h2')
ABLATION_VARIANTS = (*_ADD_ABLATIONS, *_SE_ABLATIONS)
RELIABILITY_VARIANTS = ('channel', 'spatial', 'both', 'both_corr', *ABLATION_VARIANTS)
_DEPTH_GROUPS = 8


def _make_group_spatial(channels):
    groups = _DEPTH_GROUPS
    if channels % groups:
        raise ValueError('Grouped depth spatial fusion requires channels divisible by 8')
    layer = nn.Sequential(
        nn.Conv2d(2 * channels, groups, kernel_size=1, groups=groups, bias=False),
        nn.Conv2d(groups, groups, kernel_size=3, padding=1, groups=groups, bias=False),
    )
    nn.init.zeros_(layer[1].weight)
    return layer


def _spatial_add(spatial_conv, rgb, depth, group_spatial=None):
    spatial_input = torch.cat((rgb.mean(dim=1, keepdim=True),
                               depth.mean(dim=1, keepdim=True)), dim=1)
    logits = spatial_conv(spatial_input)
    if group_spatial is None:
        rgb_weight, depth_weight = logits.sigmoid().chunk(2, dim=1)
        return rgb * rgb_weight + depth * depth_weight

    rgb_logit, depth_logit = logits.chunk(2, dim=1)
    groups = group_spatial[0].groups
    rgb_groups = rgb.unflatten(1, (groups, -1))
    depth_groups = depth.unflatten(1, (groups, -1))
    # For each group, the pointwise convolution sees its RGB channels followed by its Depth channels.
    paired = torch.cat((rgb_groups, depth_groups), dim=2).flatten(1, 2)
    depth_weight = (depth_logit + group_spatial(paired)).sigmoid().unsqueeze(2)
    return rgb * rgb_logit.sigmoid() + (depth_groups * depth_weight).flatten(1, 2)


class SEFusion(nn.Module):
    def __init__(self, channels=320, reduction=16):
        super().__init__()
        self.se_rgb = SEBlock(channels, reduction)
        self.se_depth = SEBlock(channels, reduction)

    def forward(self, rgb_feat, depth_feat):
        if rgb_feat.shape != depth_feat.shape:
            raise ValueError('SE-Add requires identical RGB/Depth feature shapes: %s / %s' %
                             (tuple(rgb_feat.shape), tuple(depth_feat.shape)))
        return self.se_rgb(rgb_feat) + self.se_depth(depth_feat)


class SESpatialFusion(SEFusion):
    """Fuse SE-weighted features using two jointly predicted spatial gates (se_spatial_add)."""

    def __init__(self, channels=320, reduction=16):
        super().__init__(channels, reduction)
        self.spatial_conv = nn.Conv2d(2, 2, kernel_size=3, padding=1)

    def forward(self, rgb_feat, depth_feat):
        if rgb_feat.shape != depth_feat.shape:
            raise ValueError('SE-Spatial-Add requires identical RGB/Depth feature shapes: %s / %s' %
                             (tuple(rgb_feat.shape), tuple(depth_feat.shape)))
        rgb = self.se_rgb(rgb_feat)
        depth = self.se_depth(depth_feat)
        return _spatial_add(self.spatial_conv, rgb, depth)


class CrossModalDepthGate(nn.Module):
    """Gate depth channels using pooled RGB and raw depth, in that order."""

    def __init__(self, depth_se):
        super().__init__()
        hidden, self.channels = depth_se.fc[0].weight.shape
        self.fc = nn.Sequential(
            nn.Linear(2 * self.channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, self.channels, bias=False),
            nn.Sigmoid(),
        ).to(depth_se.fc[0].weight)
        self.initialize_from_depth_se(depth_se)

    @torch.no_grad()
    def initialize_from_depth_se(self, depth_se):
        first = self.fc[0].weight
        rgb_columns, depth_columns = first.split(self.channels, dim=1)
        if depth_columns.shape != depth_se.fc[0].weight.shape:
            raise ValueError('Reference Depth SE channel and hidden dimensions must match')
        rgb_columns.zero_()
        depth_columns.copy_(depth_se.fc[0].weight)
        self.fc[2].weight.copy_(depth_se.fc[2].weight)

    def get_weights(self, rgb, depth):
        if rgb.shape != depth.shape or depth.ndim != 4 or depth.shape[1] != self.channels:
            raise ValueError('RGB and Depth must have identical BCHW shapes with %d channels' % self.channels)
        descriptor = torch.cat((rgb.mean(dim=(2, 3)), depth.mean(dim=(2, 3))), dim=1)
        return self.fc(descriptor).reshape(depth.shape[0], self.channels, 1, 1)

    def forward(self, rgb, depth):
        return depth * self.get_weights(rgb, depth)


class RGBGuidedDepthCorrection(nn.Module):
    """Add a group-gated, signed residual to channel-weighted depth before spatial fusion."""

    def __init__(self, channels):
        super().__init__()
        self.beta = 0.1
        self.rgb_projection = nn.Conv2d(channels, 32, kernel_size=1)
        self.depth_projection = nn.Conv2d(channels, 32, kernel_size=1)
        self.joint = nn.Sequential(nn.Conv2d(64, 32, kernel_size=1), nn.ReLU(inplace=True))
        self.gate = nn.Conv2d(32, _DEPTH_GROUPS, kernel_size=1)
        self.residual = nn.Conv2d(32, channels, kernel_size=1)
        self.zero_residual()

    def zero_residual(self):
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)

    def forward(self, rgb, depth):
        joint = self.joint(torch.cat((self.rgb_projection(rgb), self.depth_projection(depth)), dim=1))
        gates = self.gate(joint).sigmoid().unsqueeze(2)
        residual = self.residual(joint).unflatten(1, (_DEPTH_GROUPS, -1))
        return depth + self.beta * (gates * residual).flatten(1, 2)


class SEReliabilityFusion(nn.Module):
    """High-level fusion with controlled ablations of Add (A) and dual SE (G)."""

    def __init__(self, channels=320, reduction=16, *, reliability_variant='channel'):
        super().__init__()
        if reliability_variant not in RELIABILITY_VARIANTS:
            raise ValueError('Unknown reliability_variant: %s' % reliability_variant)
        self.reliability_variant = reliability_variant
        self.group_spatial = None
        self.depth_correction = None
        self.spatial_conv = None
        if reliability_variant in _SE_ABLATIONS:
            # Draw G's two SE blocks first. Only the RGB block remains in the forward path.
            # Isolate new parameters so G, H1 and H2 leave the same RNG state for shuffling.
            reference = SEFusion(channels, reduction)
            self.se_rgb = reference.se_rgb
            with torch.random.fork_rng(devices=[]):
                self.depth_gate = CrossModalDepthGate(reference.se_depth)
                if reliability_variant == 'ablation_h2':
                    self.depth_correction = RGBGuidedDepthCorrection(channels)
            return

        if reliability_variant in _ADD_ABLATIONS:
            # Match A (plain Add) in RGB features and the CPU RNG state used for shuffling.
            # Construct shared layers first so their initial weights match across B-E.
            with torch.random.fork_rng(devices=[]):
                self.se_rgb = nn.Identity()
                self.depth_gate = CrossModalDepthGate(SEBlock(channels, reduction))
                if reliability_variant != 'ablation_b':
                    self.depth_correction = RGBGuidedDepthCorrection(channels)
                if reliability_variant in ('ablation_d', 'ablation_e'):
                    self.spatial_conv = nn.Conv2d(2, 2, kernel_size=3, padding=1)
                if reliability_variant == 'ablation_e':
                    self.group_spatial = _make_group_spatial(channels)
            return

        # Drawing the reference layers in Test4 order also supports paired, seeded fresh runs.
        reference = SESpatialFusion(channels, reduction)
        self.se_rgb = reference.se_rgb
        self.spatial_conv = reference.spatial_conv
        if reliability_variant == 'spatial':
            self.se_depth = reference.se_depth
        else:
            self.depth_gate = CrossModalDepthGate(reference.se_depth)
        if reliability_variant != 'channel':
            self.group_spatial = _make_group_spatial(channels)
        if reliability_variant == 'both_corr':
            # The training entry point builds on CPU and later shuffles data using the same RNG.
            with torch.random.fork_rng(devices=[]):
                self.depth_correction = RGBGuidedDepthCorrection(channels)

    def initialize_from_test4(self, reference):
        """Copy a fresh or checkpoint-loaded Test4 fusion layer with matching dimensions."""
        if self.reliability_variant == 'spatial':
            self.se_depth.load_state_dict(reference.se_depth.state_dict())
        else:
            self.depth_gate.initialize_from_depth_se(reference.se_depth)
        if self.reliability_variant not in _ADD_ABLATIONS:
            self.se_rgb.load_state_dict(reference.se_rgb.state_dict())
        if self.spatial_conv is not None:
            self.spatial_conv.load_state_dict(reference.spatial_conv.state_dict())
        if self.group_spatial is not None:
            nn.init.zeros_(self.group_spatial[1].weight)
        if self.depth_correction is not None:
            self.depth_correction.zero_residual()
        return self

    def forward(self, rgb_feat, depth_feat):
        if rgb_feat.shape != depth_feat.shape:
            raise ValueError('RGB and Depth features must have identical shapes')
        rgb = self.se_rgb(rgb_feat)
        if self.reliability_variant == 'spatial':
            depth = self.se_depth(depth_feat)
        else:
            depth = self.depth_gate(rgb, depth_feat)
        if self.depth_correction is not None:
            depth = self.depth_correction(rgb, depth)
        if self.spatial_conv is None:
            return rgb + depth
        return _spatial_add(self.spatial_conv, rgb, depth, self.group_spatial)
