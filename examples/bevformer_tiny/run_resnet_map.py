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
from .run_resnet_ptq import resnet_conv_names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', type=Path,
                        default=REPO / 'outputs/bevformer_tiny_resnet_map/inputs')
    parser.add_argument('--output', type=Path,
                        default=REPO / 'outputs/bevformer_tiny_resnet_map/predictions')
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--ptq', type=Path,
                        default=REPO / 'outputs/bevformer_tiny_resnet_int8/modelopt_resnet_int8.pth')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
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
    args.output.mkdir(parents=True)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)['state_dict']
    for mode in ('fp32', 'resnet_int8'):
        model = BEVFormerTiny()
        if mode == 'fp32':
            model.load_state_dict(state, strict=True)
        else:
            model = mto.restore(model, args.ptq)
            enabled = {name for name, module in model.named_modules()
                       if isinstance(module, TensorQuantizer) and module.is_enabled}
            expected = {name + '.' + suffix for name in resnet_conv_names(model)
                        for suffix in ('input_quantizer', 'weight_quantizer')}
            if enabled != expected:
                raise ValueError('Quantizer scope mismatch')
        model.cuda().eval()
        previous_scene = None
        prev_bev = None
        destination = args.output / mode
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
                  'quantization': 'ModelOpt fake quant, ResNet Conv only'}
    (args.output / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')


if __name__ == '__main__':
    main()
