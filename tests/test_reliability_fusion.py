"""Checks for RGB-conditioned depth gating, correction and grouped spatial fusion."""

import unittest

import torch

from network.fusion import SEReliabilityFusion, SESpatialFusion


class ReliabilityFusionTests(unittest.TestCase):
    @torch.no_grad()
    def test_h_ablations_use_se_rgb_to_gate_and_correct_depth_before_add(self):
        rgb = torch.full((1, 8, 2, 3), 4.)
        depth = torch.full_like(rgb, 2.)
        for variant in ('ablation_h1', 'ablation_h2'):
            with self.subTest(variant=variant):
                fusion = SEReliabilityFusion(8, 4, reliability_variant=variant)
                for parameter in fusion.parameters():
                    parameter.zero_()
                layers = {'se_rgb', 'depth_gate'}
                fusion.depth_gate.fc[0].weight[0, 0] = 1
                fusion.depth_gate.fc[0].weight[0, 8] = 0.5
                fusion.depth_gate.fc[2].weight[:, 0] = 1
                se_rgb = 0.5 * rgb
                weighted = depth * (se_rgb + 0.5 * depth).sigmoid()
                if variant == 'ablation_h2':
                    layers.add('depth_correction')
                    correction = fusion.depth_correction
                    correction.rgb_projection.weight[0, 0, 0, 0] = 1
                    correction.depth_projection.weight[0, 0, 0, 0] = 1
                    correction.joint[0].weight[0, [0, 32], 0, 0] = 1
                    correction.residual.weight[:, 0, 0, 0] = 1
                    weighted += 0.1 * 0.5 * (se_rgb + weighted)
                self.assertEqual({key.split('.')[0] for key in fusion.state_dict()}, layers)
                torch.testing.assert_close(fusion(rgb, depth), se_rgb + weighted)

    def test_h_ablations_train_rgb_se_and_zero_initialized_weights(self):
        features = torch.ones(2, 8, 3, 5)
        for variant in ('ablation_h1', 'ablation_h2'):
            with self.subTest(variant=variant):
                fusion = SEReliabilityFusion(8, 4, reliability_variant=variant)
                with torch.no_grad():
                    for parameter in fusion.se_rgb.parameters():
                        parameter.fill_(0.1)
                    fusion.depth_gate.fc[0].weight[:, 8:].fill_(0.1)
                    fusion.depth_gate.fc[2].weight.fill_(0.1)
                fusion(features, features).sum().backward()
                self.assertTrue(fusion.se_rgb.fc[0].weight.grad.abs().sum() > 0)
                self.assertTrue(fusion.depth_gate.fc[0].weight.grad[:, :8].abs().sum() > 0)
                if variant == 'ablation_h2':
                    self.assertTrue(fusion.depth_correction.residual.bias.grad.abs().sum() > 0)

    @torch.no_grad()
    def test_ablations_isolate_only_the_requested_layers_and_keep_sampler_rng(self):
        rgb, depth = torch.randn(2, 1, 16, 3, 4)
        expected = {
            'ablation_b': {'depth_gate'},
            'ablation_c': {'depth_gate', 'depth_correction'},
            'ablation_d': {'depth_gate', 'depth_correction', 'spatial_conv'},
            'ablation_e': {'depth_gate', 'depth_correction', 'spatial_conv', 'group_spatial'},
        }
        rng = torch.get_rng_state()
        shared = {}
        outputs = {}
        for variant, layers in expected.items():
            with self.subTest(variant=variant):
                fusion = SEReliabilityFusion(16, 4, reliability_variant=variant)
                self.assertTrue(torch.equal(torch.get_rng_state(), rng))
                state = fusion.state_dict()
                self.assertEqual({key.split('.')[0] for key in state}, layers)
                for key, value in shared.items():
                    torch.testing.assert_close(value, state[key], atol=0, rtol=0)
                shared = state
                outputs[variant] = fusion(rgb, depth)
        # Correction and the grouped spatial adjustment both start at zero.
        torch.testing.assert_close(outputs['ablation_b'], outputs['ablation_c'])
        torch.testing.assert_close(outputs['ablation_d'], outputs['ablation_e'])

    @torch.no_grad()
    def test_ablations_use_raw_rgb_and_apply_correction_before_spatial_weights(self):
        rgb = torch.ones(1, 16, 2, 3)
        depth = torch.full_like(rgb, 2.)
        for variant in ('ablation_b', 'ablation_c', 'ablation_d', 'ablation_e'):
            with self.subTest(variant=variant):
                fusion = SEReliabilityFusion(16, 4, reliability_variant=variant)
                for parameter in fusion.parameters():
                    parameter.zero_()
                fusion.depth_gate.fc[0].weight[0, 0] = 1
                fusion.depth_gate.fc[2].weight[:, 0] = 1
                weighted = depth * rgb.sigmoid()
                if variant != 'ablation_b':
                    fusion.depth_correction.residual.bias.fill_(2.)
                    weighted += 0.1  # beta * sigmoid(0) * 2
                if variant in ('ablation_d', 'ablation_e'):
                    fusion.spatial_conv.weight[1, 1, 1, 1] = 1
                    logits = weighted.clone()
                    if variant == 'ablation_e':
                        pointwise, spatial = fusion.group_spatial
                        pointwise.weight[0, 2, 0, 0] = 1
                        spatial.weight[0, 0, 1, 1] = 1
                        logits[:, :2] += weighted[:, :2]  # Only depth group 0.
                    expected = 0.5 * rgb + weighted * logits.sigmoid()
                else:
                    expected = rgb + weighted
                torch.testing.assert_close(fusion(rgb, depth), expected)

    def test_paired_fresh_initialization_preserves_test4_interface(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(17)
            reference = SESpatialFusion()
            torch.random.default_generator.manual_seed(17)
            fusion = SEReliabilityFusion()
        self.assertEqual(set(reference.state_dict()), {
            'se_rgb.fc.0.weight', 'se_rgb.fc.2.weight', 'se_depth.fc.0.weight',
            'se_depth.fc.2.weight', 'spatial_conv.weight', 'spatial_conv.bias',
        })
        self.assertEqual(tuple(reference.spatial_conv.weight.shape), (2, 2, 3, 3))
        with torch.no_grad():
            generator = torch.Generator().manual_seed(1)
            rgb, depth = torch.randn(2, 1, 320, 34, 40, generator=generator)
            output = fusion(rgb, depth)
            self.assertEqual(tuple(output.shape), (1, 320, 34, 40))
            torch.testing.assert_close(output, reference(rgb, depth))

    def test_initialize_from_test4_copies_weights_and_reproduces_fusion(self):
        reference = SESpatialFusion().double()
        fusion = SEReliabilityFusion().double()
        original_state = {key: value.clone() for key, value in reference.state_dict().items()}
        fusion.initialize_from_test4(reference)
        torch.testing.assert_close(reference.state_dict(), original_state, atol=0, rtol=0)

        for copied, original in [(fusion.se_rgb, reference.se_rgb),
                                 (fusion.spatial_conv, reference.spatial_conv)]:
            torch.testing.assert_close(copied.state_dict(), original.state_dict(), atol=0, rtol=0)
        first = fusion.depth_gate.fc[0].weight
        self.assertEqual(tuple(first.shape), (20, 640))
        self.assertEqual(torch.count_nonzero(first[:, :320]).item(), 0)
        torch.testing.assert_close(first[:, 320:], reference.se_depth.fc[0].weight, atol=0, rtol=0)
        torch.testing.assert_close(fusion.depth_gate.fc[2].weight, reference.se_depth.fc[2].weight,
                                   atol=0, rtol=0)
        new_storage = {p.untyped_storage().data_ptr() for p in fusion.parameters()}
        old_storage = {p.untyped_storage().data_ptr() for p in reference.parameters()}
        self.assertTrue(new_storage.isdisjoint(old_storage))

        generator = torch.Generator().manual_seed(5)
        with torch.no_grad():
            for shape in [(1, 320, 1, 1), (2, 320, 3, 5)]:
                with self.subTest(shape=shape):
                    rgb = torch.randn(shape, dtype=torch.float64, generator=generator)
                    depth = torch.randn(shape, dtype=torch.float64, generator=generator)
                    expected_gate = reference.se_depth.get_weights(depth)
                    gate = fusion.depth_gate.get_weights(fusion.se_rgb(rgb), depth)
                    torch.testing.assert_close(gate, expected_gate, atol=1e-12, rtol=1e-12)
                    torch.testing.assert_close(fusion(rgb, depth), reference(rgb, depth),
                                               atol=1e-12, rtol=1e-12)

    def test_forward_conditions_depth_on_post_se_rgb_and_raw_depth(self):
        fusion = SEReliabilityFusion(channels=2, reduction=2)
        with torch.no_grad():
            for parameter in fusion.parameters():
                parameter.zero_()
            # The hidden unit reads 0.5 * mean(post-SE RGB[1]) + mean(raw Depth[0]).
            fusion.depth_gate.fc[0].weight[0, 1] = 0.5
            fusion.depth_gate.fc[0].weight[0, 2] = 1
            fusion.depth_gate.fc[2].weight[:, 0] = torch.tensor([1., -1.])

            depth = torch.tensor([[[[0., 2.]], [[2., 4.]]]])
            for shift, hidden in [(0., 2.), (2., 2.5)]:
                with self.subTest(rgb_shift=shift):
                    rgb = torch.tensor([[[[1., 3.]], [[1., 7.]]]]) + shift
                    gate = torch.tensor([hidden, -hidden]).sigmoid().view(1, 2, 1, 1)
                    torch.testing.assert_close(fusion.depth_gate.get_weights(rgb / 2, depth), gate)
                    # Zero spatial logits give each modality a spatial weight of 0.5.
                    torch.testing.assert_close(fusion(rgb, depth), (rgb / 2 + depth * gate) / 2)

    @torch.no_grad()
    def test_grouped_variants_are_equivalent_to_test4_on_creation_and_reinitialization(self):
        generator = torch.Generator().manual_seed(3)
        rgb, depth = torch.randn(2, 2, 320, 2, 3, generator=generator)
        for variant in ('spatial', 'both'):
            with self.subTest(variant=variant), torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(31)
                reference = SESpatialFusion()
                torch.random.default_generator.manual_seed(31)
                fusion = SEReliabilityFusion(reliability_variant=variant)
                self.assertEqual(hasattr(fusion, 'se_depth'), variant == 'spatial')
                self.assertEqual(hasattr(fusion, 'depth_gate'), variant == 'both')
                pointwise, spatial = fusion.group_spatial
                self.assertEqual((pointwise.groups, spatial.groups), (8, 8))
                self.assertIsNone(pointwise.bias)
                self.assertIsNone(spatial.bias)
                self.assertEqual(tuple(pointwise.weight.shape), (8, 80, 1, 1))
                self.assertEqual(tuple(spatial.weight.shape), (8, 1, 3, 3))
                self.assertGreater(pointwise.weight.count_nonzero().item(), 0)
                self.assertEqual(spatial.weight.count_nonzero().item(), 0)
                torch.testing.assert_close(fusion(rgb, depth), reference(rgb, depth))

                spatial.weight.fill_(1.)
                another_reference = SESpatialFusion()
                fusion.initialize_from_test4(another_reference)
                self.assertEqual(spatial.weight.count_nonzero().item(), 0)
                torch.testing.assert_close(fusion(rgb, depth), another_reference(rgb, depth))

    @torch.no_grad()
    def test_both_corr_is_identity_on_creation_and_test4_reinitialization(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(23)
            baseline = SEReliabilityFusion(reliability_variant='both')
            sampler_rng = torch.get_rng_state()
            torch.random.default_generator.manual_seed(23)
            fusion = SEReliabilityFusion(reliability_variant='both_corr')
            self.assertTrue(torch.equal(torch.get_rng_state(), sampler_rng))
        shared_state = {k: v for k, v in fusion.state_dict().items() if not k.startswith('depth_correction.')}
        torch.testing.assert_close(shared_state, baseline.state_dict(), rtol=0, atol=0)
        rgb, depth = torch.randn(2, 2, 320, 2, 3, generator=torch.Generator().manual_seed(6))
        head = fusion.depth_correction.residual
        self.assertEqual(head.weight.count_nonzero().item(), 0)
        self.assertEqual(head.bias.count_nonzero().item(), 0)
        torch.testing.assert_close(fusion(rgb, depth), baseline(rgb, depth), rtol=0, atol=0)

        head.weight.fill_(1)
        head.bias.fill_(1)
        reference = SESpatialFusion()
        fusion.initialize_from_test4(reference)
        self.assertEqual(head.weight.count_nonzero().item(), 0)
        self.assertEqual(head.bias.count_nonzero().item(), 0)
        torch.testing.assert_close(fusion(rgb, depth), reference(rgb, depth))

    @torch.no_grad()
    def test_rgb_guided_residual_scales_its_40_channels_before_all_spatial_depth_uses(self):
        fusion = SEReliabilityFusion(reliability_variant='both_corr').double()
        for parameter in fusion.parameters():
            parameter.zero_()
        correction = fusion.depth_correction
        correction.rgb_projection.weight[0, 7, 0, 0] = 2
        correction.depth_projection.weight[0, 12, 0, 0] = -1
        correction.joint[0].weight[0, [0, 32], 0, 0] = 1
        slopes = torch.linspace(-1, 1, 320, dtype=torch.float64)
        correction.residual.weight[:, 0, 0, 0] = slopes
        group_slopes = torch.linspace(-2, 2, 8, dtype=torch.float64)
        correction.gate.weight[:, 0, 0, 0] = group_slopes

        raw_rgb, raw_depth = torch.randn(2, 2, 320, 2, 3, dtype=torch.float64,
                                         generator=torch.Generator().manual_seed(7))
        rgb, depth = raw_rgb / 2, raw_depth / 2  # Zero logits at both channel gates.
        joint = (2 * rgb[:, 7:8] - depth[:, 12:13]).relu()
        gates = (joint * group_slopes.view(1, 8, 1, 1)).sigmoid()
        expected_depth = depth + 0.1 * gates.repeat_interleave(40, dim=1) * joint * slopes.view(1, 320, 1, 1)
        torch.testing.assert_close(correction(rgb, depth), expected_depth, rtol=1e-12, atol=1e-12)

        # Both shared logits read the depth mean. Each local logit reads the last depth channel in its group.
        fusion.spatial_conv.weight[0, 1, 1, 1] = 1
        fusion.spatial_conv.weight[1, 1, 1, 1] = -1
        pointwise, spatial = fusion.group_spatial
        pointwise.weight[:, 79, 0, 0] = 1
        spatial.weight[:, 0, 1, 1] = 1
        mean_depth = expected_depth.mean(dim=1, keepdim=True)
        group_weights = (expected_depth[:, 39::40] - mean_depth).sigmoid()
        expected = rgb * mean_depth.sigmoid() + expected_depth * group_weights.repeat_interleave(40, dim=1)
        torch.testing.assert_close(fusion(raw_rgb, raw_depth), expected, rtol=1e-12, atol=1e-12)

    @torch.no_grad()
    def test_local_correction_pairs_modalities_and_weights_its_own_depth_channels(self):
        fusion = SEReliabilityFusion(reliability_variant='spatial').double()
        for parameter in fusion.parameters():
            parameter.zero_()
        # Each group reads a different RGB and Depth channel, including a right-hand neighbor.
        pointwise, spatial = fusion.group_spatial
        for g in range(8):
            pointwise.weight[g, g, 0, 0] = (g + 1) / 8
            pointwise.weight[g, 40 + 39 - g, 0, 0] = -0.5
            spatial.weight[g, 0, 1, 1] = (8 - g) / 8
            spatial.weight[g, 0, 1, 2] = 0.25
        fusion.spatial_conv.weight[0, 1, 1, 1] = 1
        fusion.spatial_conv.weight[1, 0, 1, 1] = -1
        generator = torch.Generator().manual_seed(4)
        raw_rgb, raw_depth = torch.randn(2, 2, 320, 3, 5, dtype=torch.float64, generator=generator)
        rgb, depth = raw_rgb / 2, raw_depth / 2  # Zero SE logits.
        expected = rgb * depth.mean(dim=1, keepdim=True).sigmoid()
        shared_depth_logit = -rgb.mean(dim=1)
        for g in range(8):
            first = 40 * g
            local = rgb[:, first + g] * ((g + 1) / 8) - 0.5 * depth[:, first + 39 - g]
            delta = local * ((8 - g) / 8)
            delta[..., :-1] += 0.25 * local[..., 1:]
            weight = (shared_depth_logit + delta).sigmoid().unsqueeze(1)
            expected[:, first:first + 40] += depth[:, first:first + 40] * weight
        torch.testing.assert_close(fusion(raw_rgb, raw_depth), expected, rtol=1e-12, atol=1e-12)

    def test_zero_initialized_rgb_columns_receive_gradients(self):
        reference = SESpatialFusion(channels=8, reduction=4)
        with torch.no_grad():
            for parameter in reference.parameters():
                parameter.fill_(0.05)  # Positive inputs keep the depth gate's ReLU active.
        fusion = SEReliabilityFusion(channels=8, reduction=4)
        fusion.initialize_from_test4(reference)
        first = fusion.depth_gate.fc[0].weight
        self.assertEqual(torch.count_nonzero(first[:, :8]).item(), 0)
        rgb = torch.ones(2, 8, 3, 5)
        depth = torch.full_like(rgb, 2.)
        fusion(rgb, depth).sum().backward()
        self.assertIsNotNone(first.grad)
        rgb_grad = first.grad[:, :8]
        self.assertTrue(torch.isfinite(rgb_grad).all())
        self.assertTrue((rgb_grad > 0).all())
