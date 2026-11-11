"""ModelOpt 0.41.0 INT8 PTQ for BEVFormer-tiny ResNet50 + SingleLevelFPN Conv layers.

Second-stage expansion of run_resnet_ptq: keeps the 53 img_backbone Conv2d
quantizers and adds the two img_neck Conv2d modules (lateral 1x1 and fpn 3x3),
so 55 Conv layers carry 110 quantizers. Calibration forwards run through the
neck so its activations calibrate on real feature statistics. Everything else
(FPN BN/ReLU, transformer, head) stays floating point.
"""

import argparse
import json
from pathlib import Path

import modelopt
import modelopt.torch.opt as mto
import modelopt.torch.quantization as mtq
import torch
from modelopt.torch.quantization.nn import TensorQuantizer
from torch import nn

from .inference_only.model import BEVFormerTiny
from .run_fp32 import DEFAULT_CHECKPOINT, DEFAULT_REFERENCE, REPO, file_sha256
from .run_resnet_ptq import (DEFAULT_CALIBRATION, evaluate, load_calibration_image,
                             quantization_config, resnet_conv_names)


DEFAULT_OUTPUT = REPO / 'outputs/bevformer_tiny_resnet_fpn_int8'


def resnet_fpn_conv_names(model):
    names = resnet_conv_names(model)
    neck = [name for name, module in model.named_modules()
            if name.startswith('img_neck.') and isinstance(module, nn.Conv2d)]
    if len(neck) != 2:
        raise RuntimeError('Expected 2 img_neck Conv layers; found {}: {}'.format(
            len(neck), neck))
    return names + neck


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration', type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument('--reference', type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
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
    names = resnet_fpn_conv_names(model)
    config = quantization_config(names)
    expected = {name + '.' + suffix for name in names
                for suffix in ('input_quantizer', 'weight_quantizer')}

    def forward_loop(quantized_model):
        with torch.no_grad(), torch.amp.autocast('cuda', enabled=False):
            for index, record in enumerate(manifest['frames']):
                images = load_calibration_image(args.calibration, record)
                quantized_model.img_neck(quantized_model.img_backbone(images))
                if (index + 1) % 16 == 0:
                    print('Calibrated {}/128'.format(index + 1), flush=True)

    model = mtq.quantize(model, config, forward_loop)
    enabled = {name: module for name, module in model.named_modules()
               if isinstance(module, TensorQuantizer) and module.is_enabled}
    if set(enabled) != expected:
        raise RuntimeError('Wrong enabled quantizers: missing={} extra={}'.format(
            sorted(expected - set(enabled)), sorted(set(enabled) - expected)))
    for name, quantizer in enabled.items():
        if quantizer.amax is None or not torch.isfinite(quantizer.amax).all():
            raise RuntimeError('Invalid calibrated amax: {}'.format(name))
    print('ResNet+FPN Conv:', len(names), 'enabled quantizers:', len(enabled), flush=True)
    results = {
        mode: evaluate(model, args.reference, settings, mode)
        for mode in ('reference', 'feedback')
    }
    args.output.mkdir(parents=True)
    checkpoint_path = args.output / 'modelopt_resnet_fpn_int8.pth'
    mto.save(model, checkpoint_path)
    report = {
        'scope': 'img_backbone + img_neck Conv2d only',
        'modelopt': modelopt.__version__,
        'torch': torch.__version__, 'cuda_runtime': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(0),
        'simulation': 'ModelOpt fake quant; not TensorRT INT8 kernel execution',
        'calibration_algorithm': 'max', 'calibration_count': manifest['count'],
        'calibration_scene_count': manifest['scene_count'],
        'calibration_manifest': str(args.calibration / 'manifest.json'),
        'calibration_forward': 'img_neck(img_backbone(images))',
        'reference': str(args.reference), 'checkpoint_sha256': settings['checkpoint_sha256'],
        'conv_modules': names, 'enabled_quantizers': sorted(enabled),
        'enabled_quantizer_count': len(enabled), 'quantization_config': config,
        'results': results, 'modelopt_checkpoint': str(checkpoint_path),
        'modelopt_checkpoint_sha256': file_sha256(checkpoint_path),
    }
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print('Report:', args.output / 'report.json', flush=True)


if __name__ == '__main__':
    main()
