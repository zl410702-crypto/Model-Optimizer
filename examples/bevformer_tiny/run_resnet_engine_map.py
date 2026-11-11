"""Run PC TensorRT first-frame and stateful Engines on nuScenes-mini val."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import torch

from .inference_only.detection import decode_detections
from .run_fp32 import REPO, file_sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path,
                        default=REPO / 'outputs/bevformer_tiny_resnet_map')
    parser.add_argument('--first-engine', type=Path, required=True)
    parser.add_argument('--stateful-engine', type=Path, required=True)
    parser.add_argument('--plugin', type=Path, required=True)
    parser.add_argument('--runner', type=Path, required=True)
    parser.add_argument('--tensorrt-lib', type=Path, required=True)
    parser.add_argument('--mode',
                        choices=('engine', 'engine_no_tf32', 'engine_fp16',
                                 'engine_int8_fp16', 'engine_fpn_int8',
                                 'engine_transformer_int8',
                                 'engine_transformer_final'),
                        default='engine')
    args = parser.parse_args()
    args.root = args.root.resolve()
    for path in (args.first_engine, args.stateful_engine, args.plugin,
                 args.runner, args.tensorrt_lib):
        if not path.exists():
            raise FileNotFoundError(path)
    destination = args.root / 'predictions' / args.mode
    if destination.exists():
        raise FileExistsError(destination)
    destination.mkdir(parents=True)
    manifest = json.loads((args.root / 'inputs/manifest.json').read_text())
    environment = os.environ.copy()
    environment['LD_LIBRARY_PATH'] = '{}:{}'.format(
        args.tensorrt_lib.resolve(), environment.get('LD_LIBRARY_PATH', ''))
    previous_scene = None
    previous_bev = None
    for record in manifest['frames']:
        first = record['scene_token'] != previous_scene
        if first:
            previous_bev = None
        previous_scene = record['scene_token']
        with np.load(args.root / 'inputs' / record['file'], allow_pickle=False) as data:
            image = np.ascontiguousarray(data['images'][None])
            if hashlib.sha256(image[0].tobytes()).hexdigest() != record['image_sha256']:
                raise ValueError('Input hash mismatch at {}'.format(record['index']))
            inputs = {'images': image, 'can_bus': data['can_bus'],
                      'lidar2img': data['lidar2img'], 'shift': data['shift']}
        frame_dir = destination / ('frame_{:04d}'.format(record['index']))
        frame_dir.mkdir()
        for name, value in inputs.items():
            np.ascontiguousarray(value, dtype=np.float32).tofile(frame_dir / (name + '.bin'))
        engine = args.first_engine if first else args.stateful_engine
        previous = '-' if first else str(previous_bev)
        result = subprocess.run(
            [str(args.runner.resolve()), str(engine.resolve()),
             str(args.plugin.resolve()), str(frame_dir), str(frame_dir), previous],
            env=environment, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError('Frame {} Engine failed: {} {}'.format(
                record['index'], result.stdout[-1000:], result.stderr[-1000:]))
        cls = np.fromfile(frame_dir / 'all_cls_scores.bin', dtype=np.float32)
        bbox = np.fromfile(frame_dir / 'all_bbox_preds.bin', dtype=np.float32)
        bev = np.fromfile(frame_dir / 'bev_embed.bin', dtype=np.float32)
        if cls.size != 6 * 900 * 10 or bbox.size != cls.size or bev.size != 2500 * 256:
            raise ValueError('Unexpected Engine output shape at {}'.format(record['index']))
        boxes, scores, labels = decode_detections(
            torch.from_numpy(cls.reshape(6, 1, 900, 10)),
            torch.from_numpy(bbox.reshape(6, 1, 900, 10)))[0]
        np.savez_compressed(str(destination / record['file']),
                            boxes=boxes.numpy(), scores=scores.numpy(), labels=labels.numpy())
        previous_bev = frame_dir / 'bev_embed.bin'
        if (record['index'] + 1) % 10 == 0:
            print('Engine {}/{}'.format(record['index'] + 1, manifest['count']), flush=True)
    provenance = {'frame_count': manifest['count'],
                  'first_engine_sha256': file_sha256(args.first_engine),
                  'stateful_engine_sha256': file_sha256(args.stateful_engine),
                  'plugin_sha256': file_sha256(args.plugin)}
    (destination / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')


if __name__ == '__main__':
    main()
