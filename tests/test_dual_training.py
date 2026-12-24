"""Integration checks for the dual-branch CLI and checkpoint lifecycle."""

from contextlib import redirect_stdout
from copy import deepcopy
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

import main
import predict
from network.backbone import mobilenetv2
from network.fusion import SEFusion, SEReliabilityFusion, SESpatialFusion
from tests.odin1_fixtures import write_odin1


DUAL_MODEL = 'deeplabv3plus_dual_mobilenet'
H_ABLATIONS = ('ablation_h1', 'ablation_h2')
ABLATIONS = ('ablation_b', 'ablation_c', 'ablation_d', 'ablation_e', *H_ABLATIONS)


class DualTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.data_root = write_odin1(temp.name, main.get_preprocess_config().source_size_hw)

    def test_new_and_restored_se_fusion_options(self):
        parser = main.get_argparser()
        dual = ['--model', DUAL_MODEL, '--input_channels', '4']
        defaults = parser.parse_args(dual)
        config = main.get_preprocess_config(4)
        self.assertEqual(main.fusion_config(defaults),
                         {'fusion_type': 'se_add', 'fusion_level': 'high', 'se_reduction': 16})
        for mode, filename_tag in [('se_add', 'seadd'), ('se_spatial_add', 'se_spatial_add')]:
            with self.subTest(mode=mode):
                flags = [*dual, '--fusion_type', mode, '--fusion_level', 'high']
                self.assertEqual(main.fusion_config(parser.parse_args(flags))['se_reduction'], 16)
                opts = parser.parse_args([*flags, '--se_reduction', '8'])
                saved = main.checkpoint_metadata(opts, config)
                self.assertEqual(main.fusion_config(defaults, saved),
                                 {'fusion_type': mode, 'fusion_level': 'high', 'se_reduction': 8})
                for kind in ('best', 'latest'):
                    self.assertEqual(main.checkpoint_filename(kind, opts, config),
                                     f'{kind}_{DUAL_MODEL}_odin1_{filename_tag}_high_r8_os16_2cls.pth')

    def test_fusion_options_reject_incompatible_models_levels_and_reductions(self):
        parser = main.get_argparser()
        dual = ['--model', DUAL_MODEL]
        spatial = ['--fusion_type', 'se_spatial_add']
        for flags in (spatial, [*dual, *spatial, '--input_channels', '3'],
                      [*dual, '--fusion_type', 'add', '--se_reduction', '8']):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                main.fusion_config(parser.parse_args(flags))
        opts = parser.parse_args(dual)
        for mode in ('se_add', 'se_spatial_add', 'se_reliable_add'):
            saved = {'model': DUAL_MODEL, 'fusion_type': mode, 'fusion_level': 'high'}
            if mode == 'se_reliable_add':
                saved['reliability_variant'] = 'both'
            self.assertEqual(main.fusion_config(opts, {**saved, 'se_reduction': 1})['se_reduction'], 1)
            for invalid in (0, -1, True, 1.5, '8'):
                with self.subTest(mode=mode, reduction=invalid), self.assertRaisesRegex(ValueError, 'se_reduction'):
                    main.fusion_config(opts, {**saved, 'se_reduction': invalid})
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, 'high'):
                main.fusion_config(opts, {**saved, 'fusion_level': 'low', 'se_reduction': 8})

    def test_reliability_variant_defaults_restore_and_checkpoint_names(self):
        parser = main.get_argparser()
        dual = ['--model', DUAL_MODEL]
        reliable = [*dual, '--fusion_type', 'se_reliable_add']
        config = main.get_preprocess_config(4)
        fresh = parser.parse_args(reliable)
        self.assertEqual(main.fusion_config(fresh), {
            'fusion_type': 'se_reliable_add', 'fusion_level': 'high',
            'se_reduction': 16, 'reliability_variant': 'both',
        })
        for variant in ('channel', 'spatial', 'both', 'both_corr', *ABLATIONS):
            with self.subTest(variant=variant):
                opts = parser.parse_args([*reliable, '--reliability_variant', variant, '--se_reduction', '8'])
                saved = main.checkpoint_metadata(opts, config)
                expected = {**main.fusion_config(fresh), 'reliability_variant': variant, 'se_reduction': 8}
                self.assertEqual(main.fusion_config(parser.parse_args(dual), saved), expected)
                self.assertEqual(main.build_model(opts).high_fusion.reliability_variant, variant)
                for kind in ('best', 'latest'):
                    self.assertEqual(main.checkpoint_filename(kind, opts, config),
                                     f'{kind}_{DUAL_MODEL}_odin1_se_reliable_add_{variant}_high_r8_os16_2cls.pth')
        for mode in ('add', 'se_add', 'se_spatial_add'):
            opts = parser.parse_args([*dual, '--fusion_type', mode])
            self.assertNotIn('reliability_variant', main.checkpoint_metadata(opts, config))
            opts.reliability_variant = 'both'
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, 'reliability_variant'):
                main.fusion_config(opts)

    def test_reliable_checkpoint_strictly_loads_the_saved_variant(self):
        parser = main.get_argparser()
        dual = ['--model', DUAL_MODEL]
        opts = parser.parse_args([*dual, '--fusion_type', 'se_reliable_add', '--reliability_variant', 'spatial'])
        config = main.get_preprocess_config(4)
        source = main.build_model(opts).eval()
        saved = {**main.checkpoint_metadata(opts, config), 'model_state': source.state_dict()}
        restored_opts = parser.parse_args(dual)
        vars(restored_opts).update(main.fusion_config(restored_opts, saved))
        restored = main.build_model(restored_opts).eval()
        with redirect_stdout(io.StringIO()), torch.inference_mode():
            main.load_checkpoint('in-memory', restored, restored_opts, config, checkpoint=saved)
            image = torch.randn(1, 4, 64, 80)
            torch.testing.assert_close(restored(image), source(image), rtol=0, atol=0)
        missing = {key: value for key, value in saved.items() if key != 'reliability_variant'}
        for invalid in (missing, {**saved, 'reliability_variant': 'channel'}):
            with self.assertRaisesRegex(ValueError, 'reliability_variant'):
                main.load_checkpoint('in-memory', restored, restored_opts, config, checkpoint=invalid)
        with self.assertRaisesRegex(ValueError, 'reliability_variant'):
            main.fusion_config(parser.parse_args(dual), missing)

    def test_h_ablations_match_seeded_dual_se_initialization_and_sampler_rng(self):
        parser = main.get_argparser()
        dual = ['--model', DUAL_MODEL, '--input_channels', '4', '--dataset', 'segorfd']
        image = torch.randn(1, 4, 64, 80, generator=torch.Generator().manual_seed(5))
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.random.default_generator.manual_seed(1)
            baseline = main.build_model(parser.parse_args([*dual, '--fusion_type', 'se_add'])).eval()
            sampler_rng = torch.get_rng_state()
            expected = baseline(image)
            for variant in H_ABLATIONS:
                with self.subTest(variant=variant):
                    torch.random.default_generator.manual_seed(1)
                    model = main.build_model(parser.parse_args([
                        *dual, '--fusion_type', 'se_reliable_add', '--reliability_variant', variant,
                    ])).eval()
                    self.assertTrue(torch.equal(torch.get_rng_state(), sampler_rng))
                    for name, param in baseline.named_parameters():
                        if not name.startswith('high_fusion.se_depth.'):
                            self.assertTrue(torch.equal(model.get_parameter(name), param), name)
                    torch.testing.assert_close(model(image), expected)

    def test_ablation_checkpoints_restore_for_prediction_without_fusion_flags(self):
        dual = ['--model', DUAL_MODEL, '--input_channels', '4']
        config = main.get_preprocess_config(4, dataset='segorfd')
        image = torch.randn(1, 4, 64, 80)
        for variant in (None, *ABLATIONS):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as temp:
                flags = ['--fusion_type', 'add'] if variant is None else [
                    '--fusion_type', 'se_reliable_add', '--reliability_variant', variant]
                opts = main.get_argparser().parse_args([*dual, '--dataset', 'segorfd', *flags])
                source = main.build_model(opts).eval()
                path = Path(temp) / main.checkpoint_filename('best', opts, config)
                torch.save({**main.checkpoint_metadata(opts, config), 'model_state': source.state_dict()}, path)

                restored_opts = predict.get_argparser().parse_args([
                    *dual, '--input', str(self.data_root / 'testing'), '--ckpt', str(path)])
                saved = predict.read_model_checkpoint(path)
                restored_opts.dataset = saved['dataset']
                vars(restored_opts).update(predict.fusion_config(restored_opts, saved))
                self.assertEqual(restored_opts.fusion_type, opts.fusion_type)
                self.assertEqual(restored_opts.reliability_variant, variant)
                restored = predict.build_model(restored_opts).eval()
                with redirect_stdout(io.StringIO()), torch.inference_mode():
                    predict.load_checkpoint(path, restored, restored_opts, config, checkpoint=saved)
                    torch.testing.assert_close(restored(image), source(image), rtol=0, atol=0)

                if variant is not None:
                    saved['reliability_variant'] = {
                        'ablation_h1': 'ablation_h2', 'ablation_h2': 'ablation_h1',
                    }.get(variant, 'both_corr')
                    with self.assertRaisesRegex(ValueError, 'reliability_variant'):
                        predict.load_checkpoint(path, restored, restored_opts, config, checkpoint=saved)

    def test_optimizer_covers_both_encoders_head_and_se_with_branch_rates(self):
        base_lr = 1e-3
        for fusion_type, layer in [('add', type(None)), ('se_add', SEFusion),
                                   ('se_spatial_add', SESpatialFusion), ('se_reliable_add', SEReliabilityFusion)]:
            with self.subTest(fusion_type=fusion_type):
                opts = main.get_argparser().parse_args([
                    '--model', DUAL_MODEL, '--input_channels', '4', '--fusion_type', fusion_type,
                ])
                model = main.build_model(opts)
                self.assertIs(type(model.high_fusion), layer)
                groups = main.optimizer_groups(model, base_lr)
                if model.high_fusion is not None:
                    fusion_group, = [group for group in groups if group['name'] == 'high_fusion']
                    self.assertEqual({id(param) for param in fusion_group['params']},
                                     {id(param) for param in model.high_fusion.parameters()})
                grouped_params = [param for group in groups for param in group['params']]
                rates = {id(param): group['lr'] for group in groups for param in group['params']}
                depth_stem = model.depth_backbone.low_level_features[0][0]
                lower_rate_ids = {id(param) for encoder in (model.rgb_backbone, model.depth_backbone)
                                  for param in encoder.parameters()}
                lower_rate_ids -= {id(param) for param in depth_stem.parameters()}
                self.assertEqual(len(rates), len(grouped_params))
                self.assertEqual(set(rates), {id(param) for param in model.parameters()})
                self.assertEqual(rates, {
                    id(param): base_lr * 0.1 if id(param) in lower_rate_ids else base_lr
                    for param in model.parameters()
                })

    def test_dual_rgb_migration_preserves_independently_initialized_depth_and_se(self):
        rgb_opts = main.get_argparser().parse_args(['--input_channels', '3'])
        dual_opts = main.get_argparser().parse_args([
            '--model', DUAL_MODEL, '--input_channels', '4', '--fusion_type', 'se_add',
        ])
        rgb = main.build_model(rgb_opts)
        with torch.no_grad():
            rgb.backbone.low_level_features[0][0].weight.fill_(-0.75)
            rgb.classifier.classifier[-1].bias.fill_(0.25)
        fake_imagenet = mobilenetv2.mobilenet_v2(pretrained=False, output_stride=16)
        with torch.no_grad():
            fake_imagenet.features[0][0].weight.fill_(0.5)
        with patch.object(mobilenetv2, 'load_state_dict_from_url',
                          return_value=fake_imagenet.state_dict()) as imagenet_loader:
            dual = main.build_model(dual_opts, pretrained_backbone=True)
        imagenet_loader.assert_called_once()
        depth_before = deepcopy(dual.depth_backbone.state_dict())
        se_before = deepcopy(dual.high_fusion.state_dict())
        metadata = main.checkpoint_metadata(rgb_opts, main.get_preprocess_config(3))
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / 'rgb.pth'
            with redirect_stdout(io.StringIO()):
                torch.save({**metadata, 'model_state': rgb.state_dict()}, source)
                main.initialize_from_rgb(source, dual, dual_opts)
            torch.testing.assert_close(dual.rgb_backbone.state_dict(), rgb.backbone.state_dict())
            torch.testing.assert_close(dual.classifier.state_dict(), rgb.classifier.state_dict())
            torch.testing.assert_close(dual.depth_backbone.state_dict(), depth_before)
            torch.testing.assert_close(dual.high_fusion.state_dict(), se_before)
            mislabeled_rgbd = {**metadata, 'input_channels': 4, 'model_state': rgb.state_dict()}
            torch.save(mislabeled_rgbd, source)
            with self.assertRaisesRegex(ValueError, 'input_channels|three-channel|RGB'):
                main.initialize_from_rgb(source, dual, dual_opts)
            wrong_classes = {**metadata, 'num_classes': 3, 'model_state': rgb.state_dict()}
            torch.save(wrong_classes, source)
            with self.assertRaisesRegex(ValueError, 'num_classes'):
                main.initialize_from_rgb(source, dual, dual_opts)

    def test_cli_lifecycle_for_add_and_se_add_with_binary_odin1(self):
        real_save = torch.save
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            partial = root / 'mid_run_se_add.pth'
            ckpt_dir = root / 'checkpoints'
            add_path = ckpt_dir / 'latest_deeplabv3plus_dual_mobilenet_odin1_add_high_os16_2cls.pth'
            se_path = ckpt_dir / 'latest_deeplabv3plus_dual_mobilenet_odin1_seadd_high_r16_os16_2cls.pth'
            cli = ['--data_root', str(self.data_root), '--model', DUAL_MODEL, '--input_channels', '4',
                   '--num_classes', '2',
                   '--batch_size', '2', '--val_batch_size', '1', '--num_workers', '0',
                   '--lr', '0.001', '--val_interval', '1', '--print_interval', '1']
            se_flags = ['--fusion_type', 'se_add', '--fusion_level', 'high', '--se_reduction', '16']

            def save_and_capture_partial(payload, path, *args, **kwargs):
                real_save(payload, path, *args, **kwargs)
                if Path(path) == se_path and payload['cur_itrs'] == 1:
                    real_save(payload, partial)

            with patch.object(main, 'PROJECT_ROOT', root), patch.object(main, 'ODIN1_INPUT_SIZE_HW', (64, 80)), \
                    patch.object(torch.cuda, 'is_available', return_value=False), patch.dict(os.environ), \
                    redirect_stdout(io.StringIO()):
                with patch('sys.argv', ['main.py', *cli, '--fusion_type', 'add', '--total_itrs', '1',
                                        '--no_pretrained_backbone']):
                    main.main()
                with patch.object(torch, 'save', side_effect=save_and_capture_partial), \
                        patch('sys.argv', ['main.py', *cli, *se_flags, '--total_itrs', '2',
                                          '--no_pretrained_backbone']):
                    main.main()

                add = torch.load(add_path, weights_only=True)
                first = torch.load(partial, weights_only=True)
                self.assertEqual((add['fusion_type'], add['fusion_level'], add['se_reduction']),
                                 ('add', 'high', None))
                self.assertEqual((first['network_type'], first['fusion_type'], first['fusion_level'],
                                  first['se_reduction']), ('dual_branch', 'se_add', 'high', 16))
                self.assertEqual(first['num_classes'], 2)
                self.assertEqual(first['class_names'], ['非可通行', '可通行'])
                self.assertEqual(first['raw_to_train_id'], {0: 0, 255: 1})
                self.assertEqual(first['cur_itrs'], 1)
                self.assertEqual(first['scheduler_state']['last_epoch'], 1)
                self.assertTrue(first['optimizer_state']['state'])

                # Resume from step one of the same two-step PolyLR plan.
                resume = ['main.py', *cli, '--continue_training', '--ckpt', str(partial)]
                with patch('sys.argv', [*resume, '--total_itrs', '2']):
                    main.main()
                resumed = torch.load(se_path, weights_only=True)
                self.assertEqual(resumed['cur_itrs'], 2)
                self.assertEqual(resumed['scheduler_state']['last_epoch'], 2)
                for prefix in ('rgb_backbone.', 'depth_backbone.', 'classifier.',
                               'high_fusion.se_rgb.', 'high_fusion.se_depth.'):
                    self.assertTrue(any(not torch.equal(value, resumed['model_state'][name])
                                        for name, value in first['model_state'].items()
                                        if name.startswith(prefix) and name.endswith('.weight')), prefix)
                with patch('sys.argv', [*resume, '--total_itrs', '3']):
                    with self.assertRaisesRegex(ValueError, 'total_itrs|resume'):
                        main.main()

                common = ['--model', DUAL_MODEL, '--ckpt', str(se_path)]
                with patch('sys.argv', ['main.py', *common, '--data_root', str(self.data_root),
                                        '--test_only', '--eval_split', 'testing', '--num_workers', '0',
                                        '--save_val_results', '--results_dir', str(root / 'eval')]):
                    main.main()
                with patch('sys.argv', ['predict.py', *common, '--input', str(self.data_root / 'testing'),
                                        '--save_val_results_to', str(root / 'infer')]):
                    predict.main()
                inferred = sorted((root / 'infer').glob('*.png'))
                self.assertEqual(len(inferred), 3)
                for path in inferred:
                    self.assertEqual(path.read_bytes(), (root / 'eval' / 'testing' / path.name).read_bytes())

                opts = main.get_argparser().parse_args(['--model', DUAL_MODEL, *se_flags])
                config = main.get_preprocess_config(4)
                model = main.build_model(opts)
                with self.assertRaisesRegex(ValueError, 'fusion_type|fusion configuration'):
                    main.load_checkpoint(add_path, model, opts, config)
                missing = {key: value for key, value in resumed.items() if key != 'fusion_level'}
                missing_path = root / 'missing_fusion.pth'
                torch.save(missing, missing_path)
                with self.assertRaisesRegex(ValueError, 'fusion_level|fusion configuration'):
                    main.load_checkpoint(missing_path, model, opts, config)

    def test_spatial_fusion_gradients_resume_and_binary_prediction(self):
        class PauseAfterCheckpoint(Exception):
            pass

        real_save = torch.save
        real_build = main.build_model
        fusion_layers = []

        def build_and_track_fusion(*args, **kwargs):
            model = real_build(*args, **kwargs)
            self.assertIsInstance(model.high_fusion, SESpatialFusion)
            fusion_layers.append(model.high_fusion)
            return model

        def save_then_pause(payload, path):
            real_save(payload, path)
            if Path(path).name.startswith('latest_') and payload['cur_itrs'] == 1:
                raise PauseAfterCheckpoint

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            latest = root / 'checkpoints' / f'latest_{DUAL_MODEL}_odin1_se_spatial_add_high_r8_os16_2cls.pth'
            cli = ['main.py', '--data_root', str(self.data_root), '--model', DUAL_MODEL,
                   '--batch_size', '2', '--val_batch_size', '1', '--num_workers', '0',
                   '--lr', '0.001', '--total_itrs', '2', '--val_interval', '1']
            with patch.object(main, 'PROJECT_ROOT', root), patch.object(main, 'ODIN1_INPUT_SIZE_HW', (64, 80)), \
                    patch.object(torch.cuda, 'is_available', return_value=False), patch.dict(os.environ), \
                    patch.object(main, 'build_model', side_effect=build_and_track_fusion), redirect_stdout(io.StringIO()):
                with patch('sys.argv', [*cli, '--fusion_type', 'se_spatial_add', '--se_reduction', '8',
                                        '--no_pretrained_backbone']), patch.object(torch, 'save', save_then_pause):
                    with self.assertRaises(PauseAfterCheckpoint):
                        main.main()
                self.assertEqual(torch.load(latest, weights_only=True)['cur_itrs'], 1)
                with patch('sys.argv', [*cli, '--continue_training', '--ckpt', str(latest)]):
                    main.main()
                resumed = torch.load(latest, weights_only=True)
                self.assertEqual((resumed['fusion_type'], resumed['fusion_level'], resumed['se_reduction']),
                                 ('se_spatial_add', 'high', 8))
                self.assertEqual((resumed['cur_itrs'], resumed['scheduler_state']['last_epoch']), (2, 2))
                self.assertEqual(resumed['class_names'], ['非可通行', '可通行'])

                first, second = fusion_layers
                self.assertEqual(set(dict(second.named_parameters())), {
                    'se_rgb.fc.0.weight', 'se_rgb.fc.2.weight', 'se_depth.fc.0.weight',
                    'se_depth.fc.2.weight', 'spatial_conv.weight', 'spatial_conv.bias',
                })
                for name, param in second.named_parameters():
                    with self.subTest(parameter=name):
                        before = first.get_parameter(name)
                        for step_param in (before, param):
                            self.assertIsNotNone(step_param.grad)
                            self.assertTrue(torch.isfinite(step_param.grad).all())
                            self.assertGreater(step_param.grad.abs().max().item(), 0)
                        self.assertFalse(torch.equal(before, param))
                        self.assertTrue(torch.equal(param, resumed['model_state']['high_fusion.' + name]))

                scores = []

                def capture_prediction(model, inputs, output):
                    for name, param in model.high_fusion.named_parameters():
                        self.assertTrue(torch.equal(param, second.get_parameter(name)), name)
                    scores.append(output.detach())

                def build_for_prediction(*args, **kwargs):
                    model = real_build(*args, **kwargs)
                    self.assertIsInstance(model.high_fusion, SESpatialFusion)
                    model.register_forward_hook(capture_prediction)
                    return model

                output_dir = root / 'predictions'
                with patch.object(predict, 'build_model', side_effect=build_for_prediction), \
                        patch('sys.argv', ['predict.py', '--model', DUAL_MODEL, '--ckpt', str(latest),
                                           '--input', str(self.data_root / 'testing'),
                                           '--save_val_results_to', str(output_dir)]):
                    predict.main()
                logits, = scores
                self.assertEqual(tuple(logits.shape), (1, 2, 64, 80))
                self.assertTrue(torch.isfinite(logits).all())
                ids = logits.argmax(1)[0].to(torch.uint8).numpy()
                expected = Image.fromarray(ids).resize(main.ODIN1_CROP_SIZE_HW[::-1], Image.Resampling.NEAREST)
                with Image.open(output_dir / 'testing_0_pred_id.png') as mask:
                    np.testing.assert_array_equal(np.asarray(mask), np.asarray(expected))


if __name__ == '__main__':
    unittest.main(verbosity=2)
