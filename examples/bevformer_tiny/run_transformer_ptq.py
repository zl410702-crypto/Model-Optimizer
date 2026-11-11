"""ModelOpt 0.41.0 INT8 PTQ for BEVFormer-tiny image encoder + Transformer Linears.

Third-stage expansion: keeps the 55 backbone/neck Conv quantizers and enables
input+weight quantizers for every nn.Linear under pts_bbox_head.transformer
EXCEPT ``sampling_offsets`` and ``attention_weights`` (tiny GEMMs whose outputs
feed the MSDeformableAttention plugin sampling parameters directly). The 12
plugin cores, LayerNorm, softmax, residual adds, and the cls/reg head stay
floating point. Calibration runs the FULL stateful model on the 128
calibration frames with feedback prev_bev, reset at scene boundaries.
"""

import argparse
import hashlib
import json
from pathlib import Path

import modelopt
import modelopt.torch.opt as mto
import modelopt.torch.quantization as mtq
import numpy as np
import torch
from modelopt.torch.quantization.nn import TensorQuantizer
from torch import nn

from .inference_only.model import BEVFormerTiny
from .run_fp32 import DEFAULT_CHECKPOINT, DEFAULT_REFERENCE, REPO, file_sha256
from .run_resnet_fpn_ptq import resnet_fpn_conv_names
from .run_resnet_ptq import (DEFAULT_CALIBRATION, evaluate, quantization_config)


DEFAULT_CALIBRATION_FULL = REPO / 'outputs/bevformer_tiny_resnet_calibration_full'
DEFAULT_OUTPUT = REPO / 'outputs/bevformer_tiny_transformer_pt_int8'
EXCLUDED_LINEARS = ('sampling_offsets', 'attention_weights')


def transformer_linear_names(model):
    names = [name for name, module in model.named_modules()
             if name.startswith('pts_bbox_head.transformer.')
             and isinstance(module, nn.Linear)
             and not name.endswith(EXCLUDED_LINEARS)
             and '.attn.' not in name]
    if not names:
        raise RuntimeError('No transformer Linear layers matched')
    return names


def load_full_inputs(directory, record):
    with np.load(directory / record['file'], allow_pickle=False) as payload:
        arrays = {key: np.ascontiguousarray(payload[key])
                  for key in ('images', 'can_bus', 'lidar2img', 'shift')}
    image = arrays['images']
    if image.shape != (6, 3, 480, 800) or image.dtype != np.float32:
        raise ValueError('Invalid calibration image shape/dtype: {}'.format(record['file']))
    if hashlib.sha256(image.tobytes()).hexdigest() != record['sha256']:
        raise ValueError('Calibration image hash mismatch: {}'.format(record['file']))
    return (torch.from_numpy(image[None].copy()).cuda(),
            torch.from_numpy(arrays['can_bus']).cuda(),
            torch.from_numpy(arrays['lidar2img']).cuda(),
            torch.from_numpy(arrays['shift']).cuda())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration', type=Path, default=DEFAULT_CALIBRATION_FULL)
    parser.add_argument('--reference', type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--linear-filter',
                        choices=('all', 'can_bus', 'value_proj', 'output_proj',
                                 'ffn', 'ffn_enc', 'ffn_wo', 'final'),
                        default='all',
                        help='diagnostic subset of the transformer Linears; '
                             'final = all except FFN (TRT 8.5 FFN activation '
                             'quantization bug)')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Refusing to overwrite existing PTQ output: {}'.format(args.output))
    if modelopt.__version__ != '0.41.0' or not torch.cuda.is_available():
        raise RuntimeError('ModelOpt 0.41.0 and CUDA are required')
    manifest = json.loads((args.calibration / 'manifest.json').read_text())
    settings = json.loads((args.reference / 'capture_settings.json').read_text())
    if manifest['count'] != len(manifest['frames']) or manifest['count'] != 128:
        raise ValueError('Expected exactly 128 calibration frames')
    if manifest['scene_count'] != 8:
        raise ValueError('Expected eight calibration scenes')
    if sorted(manifest.get('fields', [])) != ['can_bus', 'images', 'lidar2img', 'shift']:
        raise ValueError('Full-input calibration manifest required')
    if settings['cudnn_allow_tf32'] or settings['cuda_matmul_allow_tf32']:
        raise ValueError('FP32 reference must have TF32 disabled')
    if file_sha256(args.checkpoint) != settings['checkpoint_sha256']:
        raise ValueError('Checkpoint hash differs from FP32 reference')
    validation_scenes = set(manifest['held_out_validation_scene'])
    if any(record['scene_token'] in validation_scenes for record in manifest['frames']):
        raise ValueError('Calibration and validation Scene overlap')

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = BEVFormerTiny().cuda().eval()
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)['state_dict']
    model.load_state_dict(state, strict=True)
    if len(state) != 643:
        raise ValueError('Unexpected checkpoint item count')
    conv_names = resnet_fpn_conv_names(model)
    linear_names = transformer_linear_names(model)
    if args.linear_filter == 'can_bus':
        linear_names = [name for name in linear_names if 'can_bus_mlp' in name]
        if len(linear_names) != 2:
            raise RuntimeError('Expected 2 can_bus_mlp Linears; found {}'.format(
                len(linear_names)))
    elif args.linear_filter == 'value_proj':
        linear_names = [name for name in linear_names if name.endswith('value_proj')]
        if len(linear_names) != 12:
            raise RuntimeError('Expected 12 value_proj Linears; found {}'.format(
                len(linear_names)))
    elif args.linear_filter == 'output_proj':
        linear_names = [name for name in linear_names if name.endswith('output_proj')]
        if len(linear_names) != 12:
            raise RuntimeError('Expected 12 output_proj Linears; found {}'.format(
                len(linear_names)))
    elif args.linear_filter == 'ffn':
        linear_names = [name for name in linear_names if 'ffn' in name]
        if len(linear_names) != 18:
            raise RuntimeError('Expected 18 FFN Linears; found {}'.format(
                len(linear_names)))
    elif args.linear_filter == 'ffn_enc':
        linear_names = [name for name in linear_names
                        if 'ffn' in name and '.encoder.' in name]
        if len(linear_names) != 6:
            raise RuntimeError('Expected 6 encoder FFN Linears; found {}'.format(
                len(linear_names)))
    elif args.linear_filter == 'ffn_wo':
        linear_names = [name for name in linear_names if 'ffn' in name]
        if len(linear_names) != 18:
            raise RuntimeError('Expected 18 FFN Linears; found {}'.format(
                len(linear_names)))
    elif args.linear_filter == 'final':
        linear_names = [name for name in linear_names if 'ffn' not in name]
        if len(linear_names) != 27:
            raise RuntimeError('Expected 27 non-FFN Linears; found {}'.format(
                len(linear_names)))
    names = conv_names + linear_names
    config = quantization_config(names)
    # TensorRT 8.5 explicit quantization mishandles per-channel weight scales
    # on MatMul (per-channel is Conv/FC-only until TRT 8.6), so Linear weights
    # quantize per-tensor. Conv weights keep per-output-channel.
    for name in linear_names:
        config['quant_cfg'][name + '.weight_quantizer']['axis'] = None
    if args.linear_filter == 'ffn_wo':
        # Weight-only FFN diagnostic: drop the FFN activation quantizers so
        # only their weights quantize.
        names = conv_names
        config = quantization_config(names)
        for name in linear_names:
            config['quant_cfg'][name + '.weight_quantizer'] = {
                'enable': True, 'num_bits': 8, 'axis': None}
    if args.linear_filter == 'ffn_wo':
        expected = ({name + '.' + suffix for name in conv_names
                     for suffix in ('input_quantizer', 'weight_quantizer')}
                    | {name + '.weight_quantizer' for name in linear_names})
    else:
        expected = {name + '.' + suffix for name in names
                    for suffix in ('input_quantizer', 'weight_quantizer')}

    def forward_loop(quantized_model):
        with torch.no_grad(), torch.amp.autocast('cuda', enabled=False):
            previous_scene = None
            previous_bev = None
            for index, record in enumerate(manifest['frames']):
                images, can_bus, lidar2img, shift = load_full_inputs(args.calibration, record)
                if record['scene_token'] != previous_scene:
                    previous_scene = record['scene_token']
                    previous_bev = None
                result = quantized_model(images, can_bus, lidar2img, images.shape[-2:],
                                         prev_bev=previous_bev, shift=shift)
                previous_bev = result['bev_embed'].detach()
                if (index + 1) % 16 == 0:
                    print('Calibrated {}/128'.format(index + 1), flush=True)

    model = mtq.quantize(model, config, forward_loop)
    enabled = {name: module for name, module in model.named_modules()
               if isinstance(module, TensorQuantizer) and module.is_enabled}
    if set(enabled) != expected:
        raise RuntimeError('Wrong enabled quantizers: missing={} extra={}'.format(
            sorted(expected - set(enabled))[:8], sorted(set(enabled) - expected)[:8]))
    for name, quantizer in enabled.items():
        if quantizer.amax is None or not torch.isfinite(quantizer.amax).all():
            raise RuntimeError('Invalid calibrated amax: {}'.format(name))
    print('Conv:', len(conv_names), 'Linear:', len(linear_names),
          'enabled quantizers:', len(enabled), flush=True)
    results = {
        mode: evaluate(model, args.reference, settings, mode)
        for mode in ('reference', 'feedback')
    }
    args.output.mkdir(parents=True)
    checkpoint_path = args.output / 'modelopt_transformer_pt_int8.pth'
    mto.save(model, checkpoint_path)
    report = {
        'scope': 'img_backbone + img_neck Conv2d + transformer Linear '
                 '(excluding sampling_offsets/attention_weights and '
                 'nn.MultiheadAttention-internal .attn.* Linears, whose fused '
                 'fast path bypasses module calls and cannot calibrate); '
                 'Linear weights per-tensor for TensorRT 8.5 MatMul compatibility',
        'modelopt': modelopt.__version__,
        'torch': torch.__version__, 'cuda_runtime': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(0),
        'simulation': 'ModelOpt fake quant; not TensorRT INT8 kernel execution',
        'calibration_algorithm': 'max', 'calibration_count': manifest['count'],
        'calibration_scene_count': manifest['scene_count'],
        'calibration_manifest': str(args.calibration / 'manifest.json'),
        'calibration_forward': 'full stateful model, feedback prev_bev, scene reset',
        'reference': str(args.reference), 'checkpoint_sha256': settings['checkpoint_sha256'],
        'conv_modules': conv_names, 'linear_modules': linear_names,
        'enabled_quantizers': sorted(enabled),
        'enabled_quantizer_count': len(enabled), 'quantization_config': config,
        'results': results, 'modelopt_checkpoint': str(checkpoint_path),
        'modelopt_checkpoint_sha256': file_sha256(checkpoint_path),
    }
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print('Report:', args.output / 'report.json', flush=True)


if __name__ == '__main__':
    main()
