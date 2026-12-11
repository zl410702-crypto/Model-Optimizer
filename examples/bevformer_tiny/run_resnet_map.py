"""Run FP32 and ResNet-only ModelOpt fake-INT8 on nuScenes-mini validation."""

import argparse
import hashlib
import json
from pathlib import Path

import modelopt.torch.opt as mto
import numpy as np
import torch
from modelopt.torch.quantization.nn import TensorQuantizer

from .inference_only.detection import decode_detections
from .inference_only.model import BEVFormerTiny
from .run_fp32 import DEFAULT_CHECKPOINT, REPO, file_sha256
from .run_resnet_fpn_ptq import resnet_fpn_conv_names
from .run_resnet_ptq import resnet_conv_names
from .run_transformer_ptq import transformer_linear_names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', type=Path,
                        default=REPO / 'outputs/bevformer_tiny_resnet_map/inputs')
    parser.add_argument('--output', type=Path,
                        default=REPO / 'outputs/bevformer_tiny_resnet_map/predictions')
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--scope', choices=('resnet', 'resnet_fpn', 'transformer',
                                             'transformer_final', 'transformer_proj'),
                        default='resnet')
    parser.add_argument('--ptq', type=Path, default=None)
    args = parser.parse_args()
    if args.ptq is None:
        args.ptq = {
            'resnet': REPO / 'outputs/bevformer_tiny_resnet_int8/modelopt_resnet_int8.pth',
            'resnet_fpn': REPO / 'outputs/bevformer_tiny_resnet_fpn_int8/modelopt_resnet_fpn_int8.pth',
            'transformer': REPO / 'outputs/bevformer_tiny_transformer_int8/modelopt_transformer_int8.pth',
            'transformer_final': REPO / 'outputs/bevformer_tiny_transformer_final_int8/modelopt_transformer_pt_int8.pth',
            'transformer_proj': REPO / 'outputs/bevformer_tiny_transformer_attention_proj_int8/modelopt_transformer_pt_int8.pth',
        }[args.scope]
    quantized_mode = {'resnet': 'resnet_int8',
                      'resnet_fpn': 'resnet_fpn_int8',
                      'transformer': 'transformer_int8',
                      'transformer_final': 'transformer_final_int8',
                      'transformer_proj': 'transformer_proj_int8'}[args.scope]
    manifest = json.loads((args.inputs / 'manifest.json').read_text())
    if manifest['count'] != 81 or manifest['scenes'] != 2:
        raise ValueError('Expected nuScenes-mini val: 81 frames, two scenes')
    report = json.loads((args.ptq.parent / 'report.json').read_text())
    if file_sha256(args.checkpoint) != report['checkpoint_sha256']:
        raise ValueError('FP32 checkpoint differs from PTQ source')
    if file_sha256(args.ptq) != report['modelopt_checkpoint_sha256']:
        raise ValueError('PTQ checkpoint hash mismatch')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    args.output.mkdir(parents=True, exist_ok=True)
    modes = ('fp32', quantized_mode) if args.scope == 'resnet' else (quantized_mode,)
    state = (torch.load(args.checkpoint, map_location='cpu', weights_only=False)['state_dict']
             if args.scope == 'resnet' else None)
    for mode in modes:
        model = BEVFormerTiny()
        if mode == 'fp32':
            model.load_state_dict(state, strict=True)
        else:
            model = mto.restore(model, args.ptq)
            conv_names = (resnet_conv_names(model) if args.scope == 'resnet'
                          else resnet_fpn_conv_names(model))
            if args.scope == 'transformer':
                conv_names = conv_names + transformer_linear_names(model)
            elif args.scope == 'transformer_final':
                conv_names = conv_names + [name for name in
                                           transformer_linear_names(model)
                                           if 'ffn' not in name]
            elif args.scope == 'transformer_proj':
                conv_names = conv_names + [name for name in
                                           transformer_linear_names(model)
                                           if name.endswith(('value_proj', 'output_proj'))]
            enabled = {name for name, module in model.named_modules()
                       if isinstance(module, TensorQuantizer) and module.is_enabled}
            expected = {name + '.' + suffix for name in conv_names
                        for suffix in ('input_quantizer', 'weight_quantizer')}
            if enabled != expected:
                raise ValueError('Quantizer scope mismatch')
        model.cuda().eval()
        previous_scene = None
        prev_bev = None
        destination = args.output / mode
        if destination.exists():
            raise FileExistsError(destination)
        destination.mkdir()
        with torch.no_grad(), torch.amp.autocast('cuda', enabled=False):
            for record in manifest['frames']:
                if record['scene_token'] != previous_scene:
                    prev_bev = None
                previous_scene = record['scene_token']
                with np.load(args.inputs / record['file'], allow_pickle=False) as data:
                    images = np.ascontiguousarray(data['images'])
                    if hashlib.sha256(images.tobytes()).hexdigest() != record['image_sha256']:
                        raise ValueError('Image hash mismatch at {}'.format(record['index']))
                    images = torch.from_numpy(images[None]).cuda()
                    can_bus = torch.from_numpy(data['can_bus'].copy()).cuda()
                    lidar2img = torch.from_numpy(data['lidar2img'].copy()).cuda()
                    shift = torch.from_numpy(data['shift'].copy()).cuda()
                result = model(images, can_bus, lidar2img, images.shape[-2:],
                               prev_bev=prev_bev, shift=shift)
                prev_bev = result['bev_embed'].detach()
                boxes, scores, labels = decode_detections(
                    result['all_cls_scores'], result['all_bbox_preds'])[0]
                np.savez_compressed(str(destination / record['file']),
                                    boxes=boxes.cpu().numpy(), scores=scores.cpu().numpy(),
                                    labels=labels.cpu().numpy())
                if (record['index'] + 1) % 10 == 0:
                    print(mode, record['index'] + 1, '/', manifest['count'], flush=True)
        del model
        torch.cuda.empty_cache()
    provenance = {'frames': manifest['count'], 'scenes': manifest['scenes'],
                  'fp32_checkpoint_sha256': report['checkpoint_sha256'],
                  'ptq_checkpoint_sha256': report['modelopt_checkpoint_sha256'],
                  'tf32': False, 'autocast': False,
                  'quantization': {'resnet': 'ModelOpt fake quant, ResNet Conv only',
                                   'resnet_fpn': 'ModelOpt fake quant, ResNet+FPN Conv only',
                                   'transformer': 'ModelOpt fake quant, ResNet+FPN Conv + '
                                                  'transformer Linear (selective)',
                                   'transformer_final': 'ModelOpt fake quant, ResNet+FPN Conv + '
                                                        '27 transformer Linears (FFN excluded '
                                                        'for TRT 8.5)',
                                   'transformer_proj': 'ModelOpt fake quant, ResNet+FPN Conv + '
                                                       '24 attention value/output projection Linears'}[args.scope]}
    (args.output / quantized_mode / 'provenance.json').write_text(
        json.dumps(provenance, indent=2) + '\n')


if __name__ == '__main__':
    main()
