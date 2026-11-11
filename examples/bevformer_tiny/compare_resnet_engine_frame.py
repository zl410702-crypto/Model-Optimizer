"""Compare stateful TensorRT engines against ModelOpt PyTorch on one Golden frame.

Restores the saved ModelOpt ResNet-INT8 checkpoint, runs frame N of the FP32
Golden sequence with the Golden FP32 ``prev_bev``, then runs each given
stateful engine on identical inputs through the C++ runner. Reports MaxAE/MAE/
MSE for BEV, classification, and regression against both the ModelOpt PyTorch
outputs and the FP32 Golden tensors.
"""

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import torch

import modelopt.torch.opt as mto

from .inference_only.model import BEVFormerTiny
from .run_fp32 import REPO, file_sha256
from .run_resnet_ptq import load_validation_inputs

DEFAULT_REFERENCE = REPO.parent / (
    'BEVFormer/golden_tensors_fp32/fcbccedd61424f1b85dcbf8f897f9754_3e8750f3')
DEFAULT_PTQ = REPO / 'outputs/bevformer_tiny_resnet_int8/modelopt_resnet_int8.pth'


def metrics(actual, reference):
    difference = actual.astype(np.float64).reshape(-1) - reference.astype(np.float64).reshape(-1)
    return {'maxae': float(np.abs(difference).max()),
            'mae': float(np.abs(difference).mean()),
            'mse': float((difference * difference).mean())}


def run_engine(name, engine, args, inputs, prev_bev):
    frame_dir = args.output / name
    frame_dir.mkdir(parents=True, exist_ok=False)
    for key, value in inputs.items():
        np.ascontiguousarray(value, dtype=np.float32).tofile(frame_dir / (key + '.bin'))
    np.ascontiguousarray(prev_bev, dtype=np.float32).tofile(frame_dir / 'prev_bev.bin')
    environment = os.environ.copy()
    environment['LD_LIBRARY_PATH'] = '{}:{}'.format(
        args.tensorrt_lib.resolve(), environment.get('LD_LIBRARY_PATH', ''))
    result = subprocess.run(
        [str(args.runner.resolve()), str(engine.resolve()), str(args.plugin.resolve()),
         str(frame_dir), str(frame_dir), str(frame_dir / 'prev_bev.bin')],
        env=environment, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError('Engine {} failed: {} {}'.format(
            name, result.stdout[-1000:], result.stderr[-1000:]))
    outputs = {}
    filenames = {'bev': 'bev_embed.bin', 'cls': 'all_cls_scores.bin',
                 'bbox': 'all_bbox_preds.bin'}
    for key, size in (('bev', 2500 * 256), ('cls', 6 * 900 * 10), ('bbox', 6 * 900 * 10)):
        value = np.fromfile(frame_dir / filenames[key], dtype=np.float32)
        if value.size != size:
            raise ValueError('Unexpected {} output size {}'.format(key, value.size))
        outputs[key] = value
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument('--ptq', type=Path, default=DEFAULT_PTQ)
    parser.add_argument('--frame', type=int, default=1)
    parser.add_argument('--engine', action='append', required=True,
                        help='name=path, run once per engine')
    parser.add_argument('--plugin', type=Path, required=True)
    parser.add_argument('--runner', type=Path, required=True)
    parser.add_argument('--tensorrt-lib', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.frame < 1 or args.frame > 2:
        raise ValueError('Only frames 1 and 2 have a Golden predecessor')
    args.output.mkdir(parents=True, exist_ok=False)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    settings = json.loads((args.reference / 'capture_settings.json').read_text())
    images, can_bus, lidar2img, shift = load_validation_inputs(
        args.reference, args.frame, settings['input_sha256'])
    previous = args.reference / 'frame_{:03d}'.format(args.frame - 1)
    prev_bev = np.load(previous / 'bev/final_bev.npy', allow_pickle=False)
    base = args.reference / 'frame_{:03d}'.format(args.frame)

    model = mto.restore(BEVFormerTiny(), str(args.ptq)).cuda().eval()
    with torch.no_grad(), torch.amp.autocast('cuda', enabled=False):
        output = model(images, can_bus, lidar2img, images.shape[-2:],
                       prev_bev=torch.from_numpy(prev_bev.copy()).cuda(), shift=shift)
    pytorch = {'bev': output['bev_embed'].detach().cpu().numpy().reshape(-1),
               'cls': output['all_cls_scores'].detach().cpu().numpy().reshape(-1),
               'bbox': output['all_bbox_preds'].detach().cpu().numpy().reshape(-1)}
    golden = {'bev': np.load(base / 'bev/final_bev.npy', allow_pickle=False),
              'cls': np.load(base / 'detection/cls_scores.npy', allow_pickle=False),
              'bbox': np.load(base / 'detection/bbox_preds.npy', allow_pickle=False)}

    report = {'frame': args.frame, 'reference': str(args.reference),
              'ptq_sha256': file_sha256(args.ptq),
              'pytorch_vs_golden': {key: metrics(pytorch[key], golden[key])
                                    for key in pytorch},
              'engines': {}}
    inputs = {'images': images.cpu().numpy(), 'can_bus': can_bus.cpu().numpy(),
              'lidar2img': lidar2img.cpu().numpy(), 'shift': shift.cpu().numpy()}
    for item in args.engine:
        name, _, path = item.partition('=')
        if not name or not path:
            raise ValueError('--engine expects name=path')
        outputs = run_engine(name, Path(path), args, inputs, prev_bev)
        report['engines'][name] = {
            'path': path, 'sha256': file_sha256(Path(path)),
            'vs_pytorch': {key: metrics(outputs[key], pytorch[key]) for key in outputs},
            'vs_golden': {key: metrics(outputs[key], golden[key]) for key in outputs}}
    (args.output / 'comparison.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
