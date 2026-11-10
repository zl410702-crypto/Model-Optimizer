"""ModelOpt 0.41.0 INT8 PTQ for BEVFormer-tiny ResNet50 Conv layers only."""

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
from .run_fp32 import DEFAULT_CHECKPOINT, DEFAULT_REFERENCE, REPO, compare, file_sha256


DEFAULT_CALIBRATION = REPO / 'outputs/bevformer_tiny_resnet_calibration_images'
DEFAULT_OUTPUT = REPO / 'outputs/bevformer_tiny_resnet_int8'


def resnet_conv_names(model):
    names = [name for name, module in model.named_modules()
             if name.startswith('img_backbone.') and isinstance(module, nn.Conv2d)]
    if len(names) != 53:
        raise RuntimeError('Expected 53 ResNet Conv layers; found {}'.format(len(names)))
    return names


def quantization_config(conv_names):
    quant_cfg = {'default': {'enable': False}}
    for name in conv_names:
        quant_cfg[name + '.input_quantizer'] = {
            'enable': True, 'num_bits': 8, 'axis': None}
        quant_cfg[name + '.weight_quantizer'] = {
            'enable': True, 'num_bits': 8, 'axis': 0}
    return {'quant_cfg': quant_cfg, 'algorithm': 'max'}


def load_calibration_image(directory, record):
    with np.load(directory / record['file'], allow_pickle=False) as payload:
        image = np.ascontiguousarray(payload['images'])
    if image.shape != (6, 3, 480, 800) or image.dtype != np.float32:
        raise ValueError('Invalid calibration image shape/dtype: {}'.format(record['file']))
    digest = hashlib.sha256(image.tobytes()).hexdigest()
    if digest != record['sha256']:
        raise ValueError('Calibration image hash mismatch: {}'.format(record['file']))
    return torch.from_numpy(image).cuda()


def load_validation_inputs(reference, index, input_hashes):
    frame = 'frame_{:03d}'.format(index)
    base = reference / frame
    image = np.load(base / 'input/images.npy', allow_pickle=False)
    digest = hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()
    if digest != input_hashes[frame]:
        raise ValueError('Validation image hash mismatch: {}'.format(frame))
    return (torch.from_numpy(image[None].copy()).cuda(),
            torch.from_numpy(np.load(base / 'input/can_bus.npy')).cuda(),
            torch.from_numpy(np.load(base / 'input/lidar2img.npy')).cuda(),
            torch.from_numpy(np.load(base / 'temporal/shift.npy')).cuda())


def selection_metrics(actual_logits, reference_logits, count=300):
    actual = actual_logits[-1, 0].sigmoid().reshape(-1).topk(count).indices.cpu().numpy()
    expected = torch.from_numpy(reference_logits[-1, 0]).sigmoid().reshape(-1)
    expected = expected.topk(count).indices.numpy()
    return {'topk_count': count,
            'same_rank_count': int(np.count_nonzero(actual == expected)),
            'topk_overlap_count': int(np.intersect1d(actual, expected).size)}


def evaluate(model, reference, settings, history_mode):
    captured = {}
    handles = [
        model.img_backbone.register_forward_hook(
            lambda module, inputs, output: captured.__setitem__('backbone/c5.npy', output[-1])),
        model.img_neck.register_forward_hook(
            lambda module, inputs, output: captured.__setitem__('fpn/level_0.npy', output[0])),
    ]
    results = {}
    history = None
    try:
        with torch.no_grad(), torch.amp.autocast('cuda', enabled=False):
            for index in range(3):
                frame = 'frame_{:03d}'.format(index)
                base = reference / frame
                images, can_bus, lidar2img, shift = load_validation_inputs(
                    reference, index, settings['input_sha256'])
                if index and history_mode == 'reference':
                    previous = reference / 'frame_{:03d}'.format(index - 1)
                    history = torch.from_numpy(np.load(previous / 'bev/final_bev.npy')).cuda()
                output = model(images, can_bus, lidar2img, images.shape[-2:],
                               prev_bev=history, shift=shift)
                history = output['bev_embed'].detach()
                tensors = {
                    **captured,
                    'bev/final_bev.npy': output['bev_embed'],
                    'detection/cls_scores.npy': output['all_cls_scores'],
                    'detection/bbox_preds.npy': output['all_bbox_preds'],
                }
                results[frame] = {
                    name: compare(tensor, np.load(base / name, allow_pickle=False))
                    for name, tensor in tensors.items()
                }
                results[frame]['detection/selection'] = selection_metrics(
                    output['all_cls_scores'], np.load(base / 'detection/cls_scores.npy'))
                print(history_mode, frame, json.dumps(results[frame]), flush=True)
    finally:
        for handle in handles:
            handle.remove()
    return results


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
    names = resnet_conv_names(model)
    config = quantization_config(names)
    expected = {name + '.' + suffix for name in names
                for suffix in ('input_quantizer', 'weight_quantizer')}

    def forward_loop(quantized_model):
        with torch.no_grad(), torch.amp.autocast('cuda', enabled=False):
            for index, record in enumerate(manifest['frames']):
                images = load_calibration_image(args.calibration, record)
                quantized_model.img_backbone(images)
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
    print('ResNet Conv:', len(names), 'enabled quantizers:', len(enabled), flush=True)
    results = {
        mode: evaluate(model, args.reference, settings, mode)
        for mode in ('reference', 'feedback')
    }
    args.output.mkdir(parents=True)
    checkpoint_path = args.output / 'modelopt_resnet_int8.pth'
    mto.save(model, checkpoint_path)
    report = {
        'scope': 'img_backbone Conv2d only', 'modelopt': modelopt.__version__,
        'torch': torch.__version__, 'cuda_runtime': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(0),
        'simulation': 'ModelOpt fake quant; not TensorRT INT8 kernel execution',
        'calibration_algorithm': 'max', 'calibration_count': manifest['count'],
        'calibration_scene_count': manifest['scene_count'],
        'calibration_manifest': str(args.calibration / 'manifest.json'),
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
