"""Fusion-layer checks for independent RGB and depth spatial gates."""

import unittest

import torch

from network.fusion import SESpatialFusion


class SpatialFusionTests(unittest.TestCase):
    def test_joint_post_se_gates_weight_their_own_full_features(self):
        fusion = SESpatialFusion(channels=320, reduction=16)
        # Symmetric offsets sum to zero and give every channel a distinct value.
        offset = (torch.arange(320, dtype=torch.float32) - 159.5).view(1, 320, 1, 1) / 256
        rgb = 2 * torch.tensor([[1., 2.], [3., 2.]]) + offset
        depth = 2 * torch.tensor([[3., 1.], [2., 3.]]) - 2 * offset
        with torch.no_grad():
            # Zero SE logits give a known scale of 1/2 in both branches.
            fusion.se_rgb.fc[2].weight.zero_()
            fusion.se_depth.fc[2].weight.zero_()
            conv = fusion.spatial_conv
            conv.weight.zero_()
            conv.bias.zero_()
            conv.weight[0, 0, 1, 1] = 1
            conv.weight[0, 1, 1, 0] = 1
            conv.weight[1, 0, 1, 1] = -1
            conv.weight[1, 1, 1, 1] = 1

        # After SE, the two matrices above are the channel means at each pixel.
        # RGB gate uses RGB plus left-neighbor depth. Depth gate uses depth minus RGB.
        rgb_weight = torch.tensor([[1., 5.], [3., 4.]]).sigmoid()
        depth_weight = torch.tensor([[2., -1.], [-1., 1.]]).sigmoid()
        expected = (rgb / 2) * rgb_weight + (depth / 2) * depth_weight
        torch.testing.assert_close(fusion(rgb, depth), expected, rtol=1e-6, atol=1e-7)

    def test_default_channels_preserve_shape_and_backpropagate(self):
        fusion = SESpatialFusion()
        # Positive inputs and small positive weights keep each SE ReLU active.
        with torch.no_grad():
            for parameter in fusion.parameters():
                parameter.fill_(0.001)
        rgb = torch.ones(2, 320, 3, 5, requires_grad=True)
        depth = torch.full_like(rgb, 2., requires_grad=True)
        output = fusion(rgb, depth)
        self.assertEqual(output.shape, rgb.shape)
        output.mean().backward()
        for name, tensor in [('rgb', rgb), ('depth', depth), *fusion.named_parameters()]:
            with self.subTest(tensor=name):
                self.assertIsNotNone(tensor.grad)
                self.assertTrue(torch.isfinite(tensor.grad).all())
                self.assertGreater(tensor.grad.abs().sum().item(), 0.)
