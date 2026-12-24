"""Check segorfd encoding and external validation routing without training."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

import main
from tests.odin1_fixtures import write_odin1
from utils.preprocessing import normalize_depth


class SegorfdConfigTests(unittest.TestCase):
    def test_depth_units_and_checkpoint_metadata(self):
        opts = main.get_argparser().parse_args(['--dataset', 'segorfd', '--input_channels', '4'])
        config = main.get_preprocess_config(4, dataset=opts.dataset)
        self.assertEqual(config.source_size_hw, (960, 1280))
        self.assertEqual(config.crop_size_hw, (960, 1280))
        self.assertEqual(config.input_size_hw, (480, 640))
        self.assertEqual(config.depth_scale, 256.0)
        depth = normalize_depth(np.array([[0, 2560]], np.uint16), config)
        self.assertEqual(depth[0, 0, 0].item(), 0.0)
        self.assertAlmostEqual(depth[0, 0, 1].item(),
                               (10.0 - config.depth_mean) / config.depth_std, places=6)
        metadata = main.checkpoint_metadata(opts, config)
        self.assertEqual(metadata['dataset'], 'segorfd')
        self.assertEqual(metadata['depth_encoding']['raw'], 'floor(z_depth_m * 256)')
        self.assertEqual(metadata['preprocess_config'], config.to_dict())
        self.assertIn('_segorfd_rgbd4_', main.checkpoint_filename('latest', opts, config))

    def test_separate_training_and_validation_roots(self):
        with tempfile.TemporaryDirectory() as folder:
            train_root = write_odin1(Path(folder) / 'train_data', (8, 8), (('training', 2),))
            val_root = write_odin1(Path(folder) / 'validation_data', (8, 8), (('validation', 1),))
            opts = main.get_argparser().parse_args([
                '--dataset', 'segorfd', '--data_root', str(train_root), '--val_root', str(val_root)])
            config = replace(main.get_preprocess_config(4, dataset='segorfd'),
                             source_size_hw=(8, 8), crop_size_hw=(8, 8), input_size_hw=(4, 4))
            train, val = main.get_dataset(opts, config)
            self.assertEqual(train.root, train_root.resolve())
            self.assertEqual(val.root, val_root.resolve())
            self.assertEqual((len(train), len(val)), (2, 1))
            self.assertFalse(set(train.sample_ids) & set(val.sample_ids))
            for dataset in (train, val):
                image, target = dataset[0]
                self.assertEqual(tuple(image.shape), (4, 4, 4))
                self.assertEqual(tuple(target.shape), (4, 4))
                self.assertTrue(torch.isfinite(image).all())

    def test_default_validation_root_and_existing_depth_scales(self):
        with tempfile.TemporaryDirectory() as folder:
            root = write_odin1(Path(folder), (8, 8), (('training', 2), ('validation', 1)))
            opts = main.get_argparser().parse_args(['--data_root', str(root), '--input_channels', '3'])
            config = replace(main.get_preprocess_config(3),
                             source_size_hw=(8, 8), crop_size_hw=(8, 8), input_size_hw=(4, 4))
            train, val = main.get_dataset(opts, config)
            self.assertEqual(train.root, val.root)
        self.assertEqual(main.get_preprocess_config(4, dataset='odin1').depth_scale, 256.0)
        self.assertEqual(main.get_preprocess_config(4, dataset='segoakdata').depth_scale, 1000.0)


if __name__ == '__main__':
    unittest.main()
