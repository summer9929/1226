"""DeepLabV3+ odin1 training/evaluation and the single preprocessing declaration."""

import argparse
import json
import os
from pathlib import Path
import pickle
import random

import numpy as np
import torch
from torch import nn
from torch.utils import data
from tqdm import tqdm

import network
from network.dual_branch import DualBranchDeepLabV3Plus
from network.fusion import RELIABILITY_VARIANTS
from network.input_fusion import expand_rgb_input, input_conv
import utils
from datasets import Odin1
from metrics import BOUNDARY_TOLERANCE_PX, StreamSegMetrics
from utils import ext_transforms as et
from utils.preprocessing import PreprocessConfig, SegmentationPreprocessor
from utils.seg_visualization import make_visuals, save_sample_results
from utils.training_history import TrainingHistory

PROJECT_ROOT = Path(__file__).resolve().parent
DUAL_MODEL = 'deeplabv3plus_dual_mobilenet'
FUSION_KEYS = ('fusion_type', 'fusion_level', 'se_reduction')
SE_FUSION_TYPES = ('se_add', 'se_spatial_add', 'se_reliable_add')
FUSION_TYPES = ('add', *SE_FUSION_TYPES)
DATASET_ROOTS = {'odin1': 'odin1_binary', 'segoakdata': 'segoakdata', 'segorfd': 'segorfd'}
# All dimensions use (height, width). Change network input size ONLY here.
ODIN1_SOURCE_SIZE_HW = (1296, 1600)
ODIN1_CROP_SIZE_HW = (1088, 1280)
ODIN1_INPUT_SIZE_HW = (544, 640)
ODIN1_MEAN = (0.485, 0.456, 0.406)
ODIN1_STD = (0.229, 0.224, 0.225)
ODIN1_DEPTH_MEAN = 2.161799
ODIN1_DEPTH_STD = 2.206930
SEGOAKDATA_SOURCE_SIZE_HW = (960, 1280)
SEGOAKDATA_INPUT_SIZE_HW = (480, 640)
SEGOAKDATA_DEPTH_MEAN = 1.8951718087280494
SEGOAKDATA_DEPTH_STD = 2.0381571856217215
SEGORFD_SOURCE_SIZE_HW = (960, 1280)
SEGORFD_INPUT_SIZE_HW = (480, 640)
# Training valid pixels after nearest-neighbor resizing, decoded with raw / 256.
SEGORFD_DEPTH_MEAN = 10.751770030600795
SEGORFD_DEPTH_STD = 4.838299081441269


def get_preprocess_config(input_channels=4, *, dataset='odin1'):
    if dataset == 'odin1':
        return PreprocessConfig(ODIN1_SOURCE_SIZE_HW, ODIN1_CROP_SIZE_HW,
                                ODIN1_INPUT_SIZE_HW, ODIN1_MEAN, ODIN1_STD,
                                input_channels=input_channels, depth_mean=ODIN1_DEPTH_MEAN,
                                depth_std=ODIN1_DEPTH_STD)
    if dataset == 'segoakdata':
        return PreprocessConfig(SEGOAKDATA_SOURCE_SIZE_HW, SEGOAKDATA_SOURCE_SIZE_HW,
                                SEGOAKDATA_INPUT_SIZE_HW, ODIN1_MEAN, ODIN1_STD,
                                input_channels=input_channels, depth_scale=1000.0,
                                depth_mean=SEGOAKDATA_DEPTH_MEAN, depth_std=SEGOAKDATA_DEPTH_STD)
    if dataset == 'segorfd':
        return PreprocessConfig(SEGORFD_SOURCE_SIZE_HW, SEGORFD_SOURCE_SIZE_HW,
                                SEGORFD_INPUT_SIZE_HW, ODIN1_MEAN, ODIN1_STD,
                                input_channels=input_channels, depth_scale=256.0,
                                depth_mean=SEGORFD_DEPTH_MEAN, depth_std=SEGORFD_DEPTH_STD)
    raise ValueError('Unsupported dataset: %s' % dataset)


def get_transforms(config=None, *, keep_cropped_depth=False):
    """Declare both deterministic pipelines here; predict.py uses val_transform."""
    config = config or get_preprocess_config()
    train_transform = SegmentationPreprocessor(
        config,
        crop_transform=et.ExtCenterCrop(config.crop_size_hw),
        input_transform=et.ExtCompose([
            et.ExtResize(config.input_size_hw),
            et.ExtToTensor(target_type='int64'),
            et.ExtNormalize(config.mean, config.std),
        ]),
    )
    val_transform = SegmentationPreprocessor(
        config,
        crop_transform=et.ExtCenterCrop(config.crop_size_hw),
        input_transform=et.ExtCompose([
            et.ExtResize(config.input_size_hw),
            et.ExtToTensor(target_type='int64'),
            et.ExtNormalize(config.mean, config.std),
        ]),
        keep_cropped_depth=keep_cropped_depth,
    )
    return train_transform, val_transform


def available_models():
    # Only advertise backbones whose implementation is present in this checkout.
    modules = {'mobilenet': 'mobilenetv2', 'resnet50': 'resnet', 'resnet101': 'resnet',
               'hrnetv2_32': 'hrnetv2', 'hrnetv2_48': 'hrnetv2', 'xception': 'xception'}
    return sorted(name for name, value in network.modeling.__dict__.items()
                  if name.startswith('deeplab') and callable(value)
                  and any(name.endswith('_' + suffix) and
                          (Path(network.__file__).parent / 'backbone' / (module + '.py')).is_file()
                          for suffix, module in modules.items()))


def add_fusion_arguments(parser):
    parser.add_argument('--fusion_type', choices=FUSION_TYPES,
                        help='Dual model fusion (default for a new run: se_add)')
    parser.add_argument('--fusion_level', choices=['high'], help='Dual model fusion level (default: high)')
    parser.add_argument('--se_reduction', type=int,
                        help='Positive channel reduction for SE fusion modes '
                             '(new run: 16; resume: checkpoint value)')
    parser.add_argument('--reliability_variant', choices=RELIABILITY_VARIANTS,
                        help='For se_reliable_add (default: both). both_corr retains RGB SE. '
                             'For ablations without RGB SE, use --fusion_type add for A, '
                             'ablation_b for cross-modal depth gating, ablation_c for B + correction, '
                             'ablation_d or ablation_e for C + ordinary or grouped spatial gating. '
                             'With RGB SE and no spatial fusion gate, ablation_h1 uses cross-modal '
                             'depth gating and ablation_h2 adds RGB-guided depth correction.')


def fusion_config(opts, checkpoint=None):
    requested = {key: getattr(opts, key, None) for key in (*FUSION_KEYS, 'reliability_variant')}
    if opts.model != DUAL_MODEL:
        if any(value is not None for value in requested.values()):
            raise ValueError('Fusion options require --model %s' % DUAL_MODEL)
        return {}
    if opts.input_channels != 4:
        raise ValueError('The dual model requires --input_channels 4')

    saved = checkpoint if checkpoint and checkpoint.get('model') == opts.model else {}
    mode = requested['fusion_type'] or saved.get('fusion_type', 'se_add')
    level = requested['fusion_level'] or saved.get('fusion_level', 'high')
    reduction = requested['se_reduction']
    if mode not in FUSION_TYPES or level != 'high':
        raise ValueError('The dual model supports %s at fusion_level=high' % ', '.join(FUSION_TYPES))
    if mode in SE_FUSION_TYPES:
        if reduction is None:
            reduction = saved.get('se_reduction') if saved.get('fusion_type') == mode else 16
        if type(reduction) is not int or reduction <= 0:
            raise ValueError('se_reduction must be a positive integer for %s' % mode)
    elif reduction is not None:
        raise ValueError('--se_reduction requires an SE fusion mode')
    config = {'fusion_type': mode, 'fusion_level': level, 'se_reduction': reduction}
    variant = requested['reliability_variant']
    if mode == 'se_reliable_add':
        if variant is None:
            variant = saved.get('reliability_variant') if saved.get('fusion_type') == mode else 'both'
        if variant not in RELIABILITY_VARIANTS:
            raise ValueError('se_reliable_add requires reliability_variant in %s' % ', '.join(RELIABILITY_VARIANTS))
        config['reliability_variant'] = variant
    elif variant is not None:
        raise ValueError('--reliability_variant requires --fusion_type se_reliable_add')
    return config


def get_argparser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data_root', help='Dataset root (defaults to the directory for --dataset)')
    # parser.add_argument('--val_root',
    #                     help='Root containing validation/testing for evaluation (defaults to --data_root)')
    parser.add_argument('--dataset', choices=DATASET_ROOTS,
                        help='Select preprocessing and depth encoding (default: odin1 or checkpoint dataset)')
    parser.add_argument('--num_classes', type=int, choices=[Odin1.num_classes], default=Odin1.num_classes)
    parser.add_argument('--model', default='deeplabv3plus_mobilenet', choices=available_models())
    add_fusion_arguments(parser)
    parser.add_argument('--separable_conv', action='store_true')
    parser.add_argument('--output_stride', type=int, default=16, choices=[8, 16])
    parser.add_argument('--test_only', action='store_true')
    parser.add_argument('--eval_split', choices=['validation', 'testing'], default='validation',
                        help='Split evaluated with --test_only; training always validates on validation')
    parser.add_argument('--save_val_results', action='store_true')
    parser.add_argument('--results_dir', default=str(PROJECT_ROOT / 'results'))
    parser.add_argument('--total_itrs', type=int, default=30000)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--lr_policy', choices=['poly', 'step'], default='poly')
    parser.add_argument('--step_size', type=int, default=10000)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--val_batch_size', type=int, default=4)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--ckpt', default=None)
    parser.add_argument('--ckpt_name', default=None, metavar='NAME',
                        help='Custom save name: best_NAME.pth and latest_NAME.pth (default: automatic naming)')
    parser.add_argument('--input_channels', type=int, choices=[3, 4], default=4,
                        help='4: RGB-D baseline; 3: original RGB baseline')
    parser.add_argument('--init_rgb_ckpt', default=None,
                        help='Initialize RGB-D from a binary ODIN1 RGB checkpoint with a fresh optimizer')
    parser.add_argument('--init_cityscapes_ckpt', default=None,
                        help='Initialize a three-channel OS16 DeepLabV3+ MobileNetV2 from Cityscapes')
    parser.add_argument('--cityscapes_head_init', choices=('random', 'road_vs_rest'),
                        help='Initialize the binary output from scratch (default) or Cityscapes road and rest')
    parser.add_argument('--freeze_bn', action='store_true',
                        help='Keep BatchNorm running statistics fixed while training its affine parameters')
    parser.add_argument('--continue_training', action='store_true')
    parser.add_argument('--no_pretrained_backbone', action='store_true',
                        help='Train from scratch without downloading backbone weights')
    parser.add_argument('--loss_type', choices=['cross_entropy', 'focal_loss'], default='cross_entropy')
    parser.add_argument('--gpu_id', default='0')
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--random_seed', type=int, default=1)
    parser.add_argument('--print_interval', type=int, default=10)
    parser.add_argument('--val_interval', type=int, default=100)
    parser.add_argument('--enable_vis', action='store_true')
    parser.add_argument('--vis_port', default='13570')
    parser.add_argument('--vis_env', default='odin1')
    parser.add_argument('--vis_num_samples', type=int, default=8)
    return parser


def get_dataset(opts, config=None):
    dataset = getattr(opts, 'dataset', None) or 'odin1'
    config = config or get_preprocess_config(opts.input_channels, dataset=dataset)
    root = opts.data_root or PROJECT_ROOT / DATASET_ROOTS[dataset]
    train_transform, val_transform = get_transforms(config, keep_cropped_depth=opts.save_val_results)
    keep_metadata = opts.save_val_results or opts.enable_vis
    eval_split = opts.eval_split if opts.test_only else 'validation'
    # val_root = getattr(opts, 'val_root', None) or root
    val_dst = Odin1(root, eval_split, val_transform, keep_metadata)
    # val_dst = Odin1(val_root, eval_split, val_transform, keep_metadata)
    train_dst = None if opts.test_only else Odin1(root, 'training', train_transform)
    return train_dst, val_dst


def build_model(opts, pretrained_backbone=False):
    num_classes = getattr(opts, 'num_classes', Odin1.num_classes)
    if num_classes != Odin1.num_classes:
        raise ValueError('ODIN1 requires exactly %d output classes' % Odin1.num_classes)
    fusion = fusion_config(opts)
    build_args = dict(num_classes=num_classes, output_stride=opts.output_stride,
                      pretrained_backbone=pretrained_backbone)
    if fusion:
        model = network.modeling.deeplabv3plus_dual_mobilenet(
            **build_args, fusion_type=fusion['fusion_type'], se_reduction=fusion['se_reduction'],
            reliability_variant=fusion.get('reliability_variant'))
        for backbone in (model.rgb_backbone, model.depth_backbone):
            utils.set_bn_momentum(backbone, momentum=0.01)
    else:
        model = network.modeling.__dict__[opts.model](**build_args)
        expand_rgb_input(model, opts.input_channels)
        utils.set_bn_momentum(model.backbone, momentum=0.01)
    if opts.separable_conv and 'plus' in opts.model:
        network.convert_to_separable_conv(model.classifier)
    return model


def checkpoint_class_metadata():
    return {
        'num_classes': Odin1.num_classes,
        'class_names': list(Odin1.class_names), 'raw_to_train_id': dict(Odin1.raw_to_train_id),
    }


def validate_checkpoint_classes(checkpoint):
    for key, expected in checkpoint_class_metadata().items():
        saved = checkpoint.get(key)
        if saved != expected:
            raise ValueError('Checkpoint %s mismatch: saved=%r, expected=%r for binary ODIN1' %
                             (key, saved, expected))
    return Odin1.num_classes


def checkpoint_metadata(opts, config):
    dataset = getattr(opts, 'dataset', None) or 'odin1'
    millimeter_depth = dataset == 'segoakdata'
    metadata = {
        'dataset': dataset, **checkpoint_class_metadata(),
        'model': opts.model, 'output_stride': opts.output_stride,
        'separable_conv': opts.separable_conv, 'preprocess_config': config.to_dict(),
        'input_channels': config.input_channels,
        'channel_order': ['R_n', 'G_n', 'B_n', 'D_n'][:config.input_channels],
        'depth_encoding': ({'raw': 'z_mm' if millimeter_depth else 'floor(z_depth_m * 256)',
                            'axis': 'camera optical Z',
                            'invalid_raw': 0, 'saturated': False, 'numeric_clip': None,
                            'invalid_normalized': 0.0, 'interpolation': 'nearest',
                            'statistics': ('training valid pixels after resize' if millimeter_depth
                                           else 'training valid pixels after center crop and resize')}
                           if config.input_channels == 4 else None),
    }
    fusion = fusion_config(opts)
    if fusion:
        metadata.update(network_type='dual_branch', **fusion)
    return metadata


def read_model_checkpoint(path):
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError('Checkpoint not found: %s' % path)
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get('model_state'), dict):
        raise ValueError('Expected a project checkpoint with model_state: %s' % path)
    return checkpoint


def load_checkpoint(path, model, opts, config, *, checkpoint=None):
    if checkpoint is None:
        checkpoint = read_model_checkpoint(path)
    validate_checkpoint_classes(checkpoint)
    expected = checkpoint_metadata(opts, config)
    architecture_keys = ('dataset', 'model', 'output_stride', 'separable_conv', 'input_channels',
                         'channel_order', 'depth_encoding')
    if opts.model == DUAL_MODEL:
        architecture_keys += ('network_type', *FUSION_KEYS)
        if 'reliability_variant' in expected:
            architecture_keys += ('reliability_variant',)
        missing = [key for key in architecture_keys if key not in checkpoint]
        if missing:
            raise ValueError('Dual checkpoint lacks required metadata: %s' % ', '.join(missing))
    for key in architecture_keys:
        if key in checkpoint and checkpoint[key] != expected[key]:
            raise ValueError('Checkpoint %s mismatch: saved=%r, requested=%r' %
                             (key, checkpoint[key], expected[key]))
    saved = checkpoint.get('preprocess_config')
    if config.input_channels == 4:
        if any(key not in checkpoint for key in ('input_channels', 'channel_order', 'depth_encoding')):
            raise ValueError('RGB-D checkpoint lacks input metadata; use --init_rgb_ckpt for RGB migration')
        if saved != expected['preprocess_config']:
            raise ValueError('RGB-D preprocessing mismatch; use the same geometry and depth statistics')
    if saved is None:
        print('Checkpoint lacks preprocessing metadata; using the configuration declared in main.py.')
    elif saved != expected['preprocess_config']:
        print('Preprocessing differs from training. Saved: %s; current: %s' %
              (json.dumps(saved), json.dumps(expected['preprocess_config'])))
    try:
        model.load_state_dict(checkpoint['model_state'], strict=True)
    except RuntimeError as error:
        raise ValueError('Checkpoint does not match the selected binary ODIN1 model: %s' % error) from error
    print('Loaded checkpoint: %s' % path)
    return checkpoint


def initialize_from_rgb(path, model, opts):
    """Migrate only weights; RGB optimizer/scheduler and best score are never resumed."""
    checkpoint = read_model_checkpoint(path)
    validate_checkpoint_classes(checkpoint)
    dual = opts.model == DUAL_MODEL
    source_model = 'deeplabv3plus_mobilenet' if dual else opts.model
    dataset = getattr(opts, 'dataset', None) or 'odin1'
    for key, expected in (('dataset', dataset), ('model', source_model),
                          ('output_stride', opts.output_stride),
                          ('separable_conv', opts.separable_conv), ('input_channels', 3)):
        if checkpoint.get(key) != expected:
            raise ValueError('RGB checkpoint %s mismatch or missing: %r' % (key, checkpoint.get(key)))
    state = dict(checkpoint['model_state'])
    if dual:
        rgb_state = {key.removeprefix('backbone.'): value for key, value in state.items()
                     if key.startswith('backbone.')}
        head_state = {key.removeprefix('classifier.'): value for key, value in state.items()
                      if key.startswith('classifier.')}
        try:
            model.rgb_backbone.load_state_dict(rgb_state, strict=True)
            model.classifier.load_state_dict(head_state, strict=True)
        except RuntimeError as error:
            raise ValueError('RGB checkpoint does not match the dual model RGB backbone and head: %s' % error) from error
        print('Initialized dual RGB backbone and shared head from RGB checkpoint: %s' % path)
    else:
        _initialize_front_fusion_weights(model, state, path)
    print('RGB source preprocessing: %s' % checkpoint.get('preprocess_config'))


def initialize_from_cityscapes(path, model, head_init='random'):
    """Transfer the legacy RGB OS16 checkpoint to the existing binary model."""
    def legacy_float64_scalar(dtype, data):
        if dtype != np.dtype('float64') or type(data) is not bytes or len(data) != 8:
            raise ValueError('Expected a float64 metric in the legacy Cityscapes checkpoint')
        return float(np.frombuffer(data, dtype=dtype, count=1)[0])

    # The checkpoint was saved before NumPy moved this pickle name to numpy._core.
    legacy_float64_scalar.__module__ = 'numpy.core.multiarray'
    legacy_float64_scalar.__name__ = legacy_float64_scalar.__qualname__ = 'scalar'
    with torch.serialization.safe_globals([np.dtype, type(np.dtype('float64')), legacy_float64_scalar]):
        source = read_model_checkpoint(path)['model_state']

    target = model.state_dict()
    missing = sorted(target.keys() - source.keys())
    unexpected = sorted(source.keys() - target.keys())
    if missing or unexpected:
        raise ValueError('Cityscapes model keys differ: missing=%s, unexpected=%s' % (missing, unexpected))
    source_head_shapes = {
        'classifier.classifier.3.weight': (19, 256, 1, 1),
        'classifier.classifier.3.bias': (19,),
    }
    transferred = {'backbone': 0, 'aspp': 0, 'decoder': 0}
    for key, value in source.items():
        expected_shape = source_head_shapes.get(key, target[key].shape)
        if not isinstance(value, torch.Tensor):
            raise ValueError('Cityscapes model_state entry %s must be a tensor' % key)
        if tuple(value.shape) != tuple(expected_shape):
            raise ValueError('Cityscapes shape mismatch for %s: saved=%s, expected=%s' %
                             (key, tuple(value.shape), tuple(expected_shape)))
        if key in source_head_shapes:
            if head_init == 'road_vs_rest':
                # Source train ID 0 is road. The target uses ID 1 for traversable.
                target[key] = torch.cat((value[1:].mean(dim=0, keepdim=True), value[:1]))
        else:
            target[key] = value
            part = ('backbone' if key.startswith('backbone.')
                    else 'aspp' if key.startswith('classifier.aspp.') else 'decoder')
            transferred[part] += 1

    model.load_state_dict(target, strict=True)
    metadata = {
        'source': str(Path(path).expanduser().resolve()),
        'head_init': head_init,
        'transferred_state_entries': sum(transferred.values()),
        'transferred_by_module': transferred,
    }
    print('Initialized from Cityscapes: %s' % json.dumps(metadata))
    return metadata


def _initialize_front_fusion_weights(model, state, path):
    name, conv = input_conv(model)
    key = name + '.weight'
    expected_shape = (conv.out_channels, 3, *conv.kernel_size)
    if key not in state or tuple(state[key].shape) != expected_shape or conv.in_channels != 4:
        raise ValueError('RGB migration requires a matching three-channel stem and a four-channel model')
    expanded = torch.zeros_like(conv.weight, device='cpu')
    expanded[:, :3].copy_(state[key])
    state[key] = expanded
    model.load_state_dict(state, strict=True)
    print('Initialized from RGB checkpoint (fresh optimizer, Depth weights zero): %s' % path)


def dual_resume_config(opts, batches_per_epoch):
    config = {key: getattr(opts, key) for key in
              ('lr', 'lr_policy', 'total_itrs', 'weight_decay', 'loss_type', 'batch_size')}
    if opts.lr_policy == 'step':
        config['step_size'] = opts.step_size
    config['batches_per_epoch'] = batches_per_epoch
    return config


def checkpoint_filename(kind, opts, config):
    name = getattr(opts, 'ckpt_name', None)
    if name:
        return '%s_%s.pth' % (kind, name.removesuffix('.pth'))
    dataset = getattr(opts, 'dataset', None) or 'odin1'
    fusion = fusion_config(opts)
    if fusion:
        mode = fusion['fusion_type']
        # Keep the historical se_add spelling in checkpoint filenames.
        filename_mode = 'seadd' if mode == 'se_add' else mode
        if 'reliability_variant' in fusion:
            filename_mode += '_' + fusion['reliability_variant']
        suffix = f'_{filename_mode}_high'
        if fusion['se_reduction'] is not None:
            suffix += '_r%d' % fusion['se_reduction']
    else:
        suffix = '_rgbd4' if config.input_channels == 4 else ''
    return '%s_%s_%s%s_os%d_%dcls.pth' % (kind, opts.model, dataset, suffix, opts.output_stride, Odin1.num_classes)


def optimizer_groups(model, lr, *, cityscapes_finetune=False):
    raw = model.module if isinstance(model, nn.DataParallel) else model
    if cityscapes_finetune:
        head = raw.classifier
        return [
            {'name': 'backbone', 'params': list(raw.backbone.parameters()), 'lr': lr * 0.1},
            {'name': 'aspp', 'params': list(head.aspp.parameters()), 'lr': lr * 0.3},
            {'name': 'decoder', 'params': list(head.project.parameters())
             + list(head.classifier[:-1].parameters()), 'lr': lr * 0.3},
            {'name': 'output', 'params': list(head.classifier[-1].parameters()), 'lr': lr},
        ]
    if isinstance(raw, DualBranchDeepLabV3Plus):
        depth_stem = list(raw.depth_backbone.low_level_features[0][0].parameters())
        stem_ids = {id(param) for param in depth_stem}
        groups = [
            {'name': 'rgb_backbone', 'params': list(raw.rgb_backbone.parameters()), 'lr': lr * 0.1},
            {'name': 'depth_backbone', 'params': [param for param in raw.depth_backbone.parameters()
                                                  if id(param) not in stem_ids], 'lr': lr * 0.1},
            {'name': 'depth_stem', 'params': depth_stem, 'lr': lr},
            {'name': 'classifier', 'params': list(raw.classifier.parameters()), 'lr': lr},
        ]
        if raw.high_fusion is not None:
            groups.append({'name': 'high_fusion', 'params': list(raw.high_fusion.parameters()), 'lr': lr})
        return groups

    _, stem = input_conv(raw)
    if stem.in_channels == 3:
        return [{'params': list(raw.backbone.parameters()), 'lr': lr * 0.1},
                {'params': list(raw.classifier.parameters()), 'lr': lr}]
    stem_ids = {id(p) for p in stem.parameters()}
    return [
        {'params': [p for p in raw.backbone.parameters() if id(p) not in stem_ids], 'lr': lr * 0.1},
        {'params': list(stem.parameters()), 'lr': lr},
        {'params': list(raw.classifier.parameters()), 'lr': lr},
    ]


def set_training_mode(model, freeze_bn=False):
    model.train()
    if freeze_bn:
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()


def validate(opts, model, loader, device, metrics, ret_samples_ids=None):
    """Metrics use network resolution; result PNGs use the retained crop resolution."""
    metrics.reset()
    ret_samples = []
    model.eval()
    with torch.no_grad():
        for batch_index, batch in enumerate(tqdm(loader, desc=loader.dataset.split)):
            images, labels = batch[:2]
            outputs = model(images.to(device, dtype=torch.float32))
            if outputs.shape != (labels.shape[0], Odin1.num_classes, *labels.shape[1:]):
                raise ValueError('Model output and binary ODIN1 label shape mismatch')
            preds = outputs.argmax(1).cpu().numpy()
            metrics.update(labels.numpy(), preds)
            selected = ret_samples_ids is not None and batch_index in ret_samples_ids
            if opts.save_val_results or selected:
                if len(batch) != 3:
                    raise ValueError('Full-size metadata is required for visualization')
                metadata = batch[2]
                for j, pred in enumerate(preds):
                    visuals = make_visuals(metadata['cropped_rgb'][j].numpy(), pred,
                                           loader.dataset.decode_target,
                                           metadata['cropped_target'][j].numpy())
                    sid = metadata['sample_id'][j]
                    if opts.save_val_results:
                        if 'cropped_depth' in metadata:
                            visuals['depth'] = metadata['cropped_depth'][j].numpy().astype(np.uint16)
                        save_sample_results(Path(opts.results_dir) / loader.dataset.split, sid, visuals,
                                            loader.dataset.mask_gray_values)
                    if selected and j == 0:
                        ret_samples.append((sid, visuals))
    return metrics.get_results(), ret_samples


def report_score(score, config):
    h, w = config.input_size_hw
    print('Metric resolution WH: %dx%d' % (w, h))
    mean_iou = score['Mean IoU']
    print('Mean IoU: %s' % (f'{mean_iou:.6f}' if np.isfinite(mean_iou) else 'N/A'))
    class_pixels = (score['Non-traversable Pixels'], score['Traversable Pixels'])
    for class_id, (name, pixels) in enumerate(zip(Odin1.class_names, class_pixels)):
        iou = score['Class IoU'][class_id]
        print('Class %d (%s) IoU: %s (%d ground-truth pixels)' % (
            class_id, name, f'{iou:.6f}' if np.isfinite(iou) else 'N/A', pixels))
    precision = score['Traversable Precision']
    print('Traversable Precision: %s' % (f'{precision:.6f}' if np.isfinite(precision) else 'N/A'))
    rate = score['Non-traversable Error Rate']
    print('Non-traversable Error Rate: %s (%d/%d pixels)' % (
        f'{rate:.6f}' if np.isfinite(rate) else 'N/A',
        score['Non-traversable Errors'], score['Non-traversable Pixels']))
    boundary_f1 = score['Boundary F1']
    value = f'{boundary_f1:.6f}' if np.isfinite(boundary_f1) else 'N/A'
    print(f'Boundary F1 (Traversable, {BOUNDARY_TOLERANCE_PX} px): {value}')


def main():
    parser = get_argparser()
    opts = parser.parse_args()
    dual = opts.model == DUAL_MODEL
    for key in ('batch_size', 'val_batch_size', 'total_itrs', 'step_size', 'print_interval', 'val_interval'):
        if getattr(opts, key) <= 0:
            parser.error('%s must be positive' % key)
    if opts.num_workers < 0 or opts.vis_num_samples < 0:
        parser.error('num_workers and vis_num_samples must be non-negative')
    if opts.init_cityscapes_ckpt:
        if opts.ckpt or opts.init_rgb_ckpt or opts.test_only or opts.continue_training:
            parser.error('--init_cityscapes_ckpt is for fresh training and cannot be combined with '
                         '--ckpt, --init_rgb_ckpt, --test_only or --continue_training')
        if (opts.model, opts.input_channels, opts.output_stride, opts.separable_conv) != (
                'deeplabv3plus_mobilenet', 3, 16, False):
            parser.error('--init_cityscapes_ckpt requires deeplabv3plus_mobilenet, 3 input channels, '
                         'output stride 16 and ordinary convolutions')
        opts.cityscapes_head_init = opts.cityscapes_head_init or 'random'
    elif opts.cityscapes_head_init is not None:
        parser.error('--cityscapes_head_init requires --init_cityscapes_ckpt')
    if (opts.test_only or opts.continue_training) and not opts.ckpt:
        parser.error('--test_only and --continue_training require --ckpt')
    if opts.init_rgb_ckpt and (opts.ckpt or opts.test_only or opts.continue_training or opts.input_channels != 4):
        parser.error('--init_rgb_ckpt requires a fresh four-channel training run without --ckpt')
    if opts.init_rgb_ckpt and not Path(opts.init_rgb_ckpt).is_file():
        parser.error('RGB checkpoint not found: %s' % opts.init_rgb_ckpt)
    if opts.ckpt and not Path(opts.ckpt).is_file():
        parser.error('Checkpoint not found: %s' % opts.ckpt)
    if dual and opts.init_rgb_ckpt and opts.no_pretrained_backbone:
        parser.error('Dual --init_rgb_ckpt uses ImageNet initialization for the Depth backbone')
    try:
        checkpoint = read_model_checkpoint(opts.ckpt) if opts.ckpt else None
        if checkpoint is not None:
            validate_checkpoint_classes(checkpoint)
        opts.dataset = opts.dataset or (checkpoint or {}).get('dataset', 'odin1')
        config = get_preprocess_config(opts.input_channels, dataset=opts.dataset)
        vars(opts).update(fusion_config(opts, checkpoint))
    except ValueError as error:
        parser.error(str(error))
    saved_training = checkpoint.get('training_options', {}) if opts.continue_training else {}
    cityscapes_finetune = bool(opts.init_cityscapes_ckpt or saved_training.get('cityscapes_finetune'))
    opts.freeze_bn = opts.freeze_bn or saved_training.get('freeze_bn', False)
    if not (opts.test_only or opts.freeze_bn) and opts.batch_size < 2:
        parser.error('Training batch_size must be at least 2 for the existing ASPP BatchNorm')
    os.environ['CUDA_VISIBLE_DEVICES'] = opts.gpu_id
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(opts.random_seed)
    np.random.seed(opts.random_seed)
    random.seed(opts.random_seed)
    print('Device: %s; preprocessing: %s' % (device, json.dumps(config.to_dict())))
    vis = None
    if opts.enable_vis:
        from utils.visualizer import Visualizer
        vis = Visualizer(port=opts.vis_port, env=opts.vis_env)
        vis.vis_table('Options', vars(opts))
    train_dst, val_dst = get_dataset(opts, config)
    val_loader = data.DataLoader(val_dst, batch_size=opts.val_batch_size, shuffle=False,
                                 num_workers=opts.num_workers)
    print('%s %s: %d samples' % (opts.dataset, val_dst.split, len(val_dst)))
    model = build_model(opts, pretrained_backbone=(
        not opts.test_only and not opts.ckpt and not opts.no_pretrained_backbone
        and not opts.init_cityscapes_ckpt
        and (dual or not opts.init_rgb_ckpt)))
    cityscapes_initialization = (checkpoint or {}).get('cityscapes_initialization')
    if opts.init_cityscapes_ckpt:
        try:
            cityscapes_initialization = initialize_from_cityscapes(
                opts.init_cityscapes_ckpt, model, opts.cityscapes_head_init)
        except (OSError, ValueError, RuntimeError, pickle.UnpicklingError) as error:
            parser.error('Cityscapes initialization failed: %s' % error)
    elif opts.init_rgb_ckpt:
        initialize_from_rgb(opts.init_rgb_ckpt, model, opts)
    if checkpoint is not None:
        load_checkpoint(opts.ckpt, model, opts, config, checkpoint=checkpoint)
    model.to(device)
    if device.type == 'cuda' and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    metrics = StreamSegMetrics(Odin1.num_classes)
    sample_ids = set(range(min(opts.vis_num_samples, len(val_loader)))) if vis else None

    def evaluate():
        score, samples = validate(opts, model, val_loader, device, metrics, sample_ids)
        report_score(score, config)
        if vis:
            for sid, visuals in samples:
                for name in ('image', 'target_color', 'overlay'):
                    vis.vis_image('%s %s' % (sid, name), visuals[name].transpose(2, 0, 1))
        return score

    if opts.test_only:
        evaluate()
        return
    train_loader = data.DataLoader(train_dst, batch_size=opts.batch_size, shuffle=True,
                                   num_workers=opts.num_workers, drop_last=True)
    if len(train_loader) == 0:
        parser.error('batch_size exceeds training sample count; reduce --batch_size')
    run_config = dual_resume_config(opts, len(train_loader)) if dual or cityscapes_finetune else None
    optimizer = torch.optim.SGD(optimizer_groups(model, opts.lr, cityscapes_finetune=cityscapes_finetune),
                                lr=opts.lr, momentum=0.9, weight_decay=opts.weight_decay)
    scheduler = (utils.PolyLR(optimizer, opts.total_itrs, power=0.9) if opts.lr_policy == 'poly'
                 else torch.optim.lr_scheduler.StepLR(optimizer, opts.step_size, gamma=0.1))
    criterion = (utils.FocalLoss(ignore_index=Odin1.ignore_index, size_average=True)
                 if opts.loss_type == 'focal_loss' else nn.CrossEntropyLoss(ignore_index=Odin1.ignore_index))
    cur_itrs, cur_epochs, best_score = 0, 0, float('-inf')
    rgb_initialization = str(Path(opts.init_rgb_ckpt).resolve()) if opts.init_rgb_ckpt else None
    if opts.continue_training:
        for key in ('optimizer_state', 'scheduler_state', 'cur_itrs', 'best_score'):
            if key not in checkpoint:
                raise ValueError('Checkpoint cannot resume training: missing %s' % key)
        if run_config is not None and checkpoint.get('resume_config') != run_config:
            raise ValueError('%s checkpoint resume_config mismatch: saved=%r, requested=%r' %
                             ('Dual' if dual else 'Cityscapes', checkpoint.get('resume_config'), run_config))
        optimizer.load_state_dict(checkpoint['optimizer_state'])
        scheduler.load_state_dict(checkpoint['scheduler_state'])
        cur_itrs, best_score = int(checkpoint['cur_itrs']), float(checkpoint['best_score'])
        cur_epochs = int(checkpoint.get('cur_epochs', 0))
        rgb_initialization = checkpoint.get('rgb_initialization')
        if cur_itrs >= opts.total_itrs:
            print('Checkpoint already reached the configured %d iterations.' % opts.total_itrs)
            return
    previous_history_dir = checkpoint.get('history_dir') if opts.continue_training else None
    del checkpoint
    training_metadata = {}
    if cityscapes_initialization:
        training_metadata['cityscapes_initialization'] = cityscapes_initialization
    if cityscapes_initialization or opts.freeze_bn:
        training_metadata['training_options'] = {
            'cityscapes_finetune': cityscapes_finetune,
            'freeze_bn': opts.freeze_bn,
            'initial_group_lrs': {group.get('name', str(index)): group['initial_lr']
                                  for index, group in enumerate(optimizer.param_groups)},
        }
    checkpoint_dir = PROJECT_ROOT / 'checkpoints'
    checkpoint_dir.mkdir(exist_ok=True)

    def save_ckpt(kind):
        raw_model = model.module if isinstance(model, nn.DataParallel) else model
        payload = checkpoint_metadata(opts, config)
        payload.update(cur_itrs=int(cur_itrs), cur_epochs=int(cur_epochs), best_score=float(best_score),
                       model_state=raw_model.state_dict(), optimizer_state=optimizer.state_dict(),
                       scheduler_state=scheduler.state_dict())
        payload.update(training_metadata)
        payload['history_dir'] = str(history.directory)
        if rgb_initialization:
            payload['rgb_initialization'] = rgb_initialization
        if run_config is not None:
            payload['resume_config'] = run_config
        path = checkpoint_dir / checkpoint_filename(kind, opts, config)
        torch.save(payload, path)
        print('Model saved: %s' % path)

    run_name = checkpoint_filename('latest', opts, config).removeprefix('latest_').removesuffix('.pth')
    record_metadata = {
        **training_metadata,
        'arguments': vars(opts), 'model_config': checkpoint_metadata(opts, config),
        'train_samples': len(train_dst), 'validation_samples': len(val_dst),
        'metric_size_wh': list(config.input_size_hw[::-1]),
        'boundary_tolerance_px': BOUNDARY_TOLERANCE_PX,
        'resumed_from': opts.ckpt if opts.continue_training else None,
        'previous_history_dir': previous_history_dir,
        'checkpoint_files': {kind: str(checkpoint_dir / checkpoint_filename(kind, opts, config))
                             for kind in ('best', 'latest')},
    }
    lr_names = ['lr_' + group.get('name', str(index))
                for index, group in enumerate(optimizer.param_groups)]
    with TrainingHistory(opts.results_dir, run_name, metadata=record_metadata,
                         learning_rate_names=lr_names, start_iteration=cur_itrs,
                         initial_best_mean_iou=best_score) as history:
        print('Training records: %s' % history.directory)
        interval_loss, interval_count = 0.0, 0
        while cur_itrs < opts.total_itrs:
            set_training_mode(model, opts.freeze_bn)
            cur_epochs += 1
            for images, labels in train_loader:
                learning_rates = [group['lr'] for group in optimizer.param_groups]
                optimizer.zero_grad()
                loss = criterion(model(images.to(device, dtype=torch.float32)),
                                 labels.to(device, dtype=torch.long))
                loss.backward()
                optimizer.step()
                scheduler.step()
                cur_itrs += 1
                loss_value = loss.item()
                history.record_train(cur_itrs, cur_epochs, loss_value, learning_rates)
                interval_loss += loss_value
                interval_count += 1
                if vis:
                    vis.vis_scalar('Loss', cur_itrs, loss_value)
                if cur_itrs % opts.print_interval == 0:
                    print('Epoch %d, iteration %d/%d, loss %.6f' %
                          (cur_epochs, cur_itrs, opts.total_itrs, interval_loss / interval_count))
                    interval_loss, interval_count = 0.0, 0
                if cur_itrs % opts.val_interval == 0 or cur_itrs == opts.total_itrs:
                    score = evaluate()
                    history.record_validation(cur_itrs, cur_epochs, score)
                    if score['Mean IoU'] > best_score:
                        best_score = float(score['Mean IoU'])
                        save_ckpt('best')
                    save_ckpt('latest')
                    if vis:
                        vis.vis_scalar('[Val] Mean IoU', cur_itrs, score['Mean IoU'])
                        for metric in ('Boundary F1', 'Traversable Precision'):
                            if np.isfinite(score[metric]):
                                vis.vis_scalar(f'[Val] {metric}', cur_itrs, score[metric])
                        vis.vis_table('[Val] Class IoU', score['Class IoU'])
                    set_training_mode(model, opts.freeze_bn)
                if cur_itrs >= opts.total_itrs:
                    break
    print('Training summary: %s' % (history.directory / 'summary.json'))


if __name__ == '__main__':
    main()
