"""Export nuScenes train images with the original BEVFormer test pipeline.

Run with the old BEVFormer Python environment. ModelOpt does not need to load
OpenMMLab at runtime; it consumes the resulting float32 image tensors.
"""

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[2]
BEVFORMER = REPO.parent / 'BEVFormer'
DEFAULT_OUTPUT = REPO / 'outputs/bevformer_tiny_resnet_calibration_images'


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def select_indices(infos, count):
    scenes = defaultdict(list)
    for index, info in enumerate(infos):
        scenes[info['scene_token']].append(index)
    if count > len(infos):
        raise ValueError('Requested more frames than available')
    names = sorted(scenes)
    base, extra = divmod(count, len(names))
    selected = []
    for scene_index, name in enumerate(names):
        indices = scenes[name]
        take = base + (scene_index < extra)
        if len(indices) < take:
            raise ValueError('Scene {} has only {} frames'.format(name, len(indices)))
        positions = np.linspace(0, len(indices) - 1, take, dtype=np.int64)
        selected.extend(indices[int(position)] for position in positions)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count', type=int, default=128)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.count <= 0:
        raise ValueError('count must be positive')
    if args.output.exists():
        raise FileExistsError('Refusing to overwrite calibration data: {}'.format(args.output))
    if not BEVFORMER.is_dir():
        raise FileNotFoundError(BEVFORMER)
    os.chdir(BEVFORMER)
    sys.path.insert(0, str(BEVFORMER))
    sys.path.insert(0, str(BEVFORMER / 'tools'))
    from mmcv import Config
    from mmdet3d.datasets import build_dataset
    from run_golden_sample import import_plugin, pipeline_image_tensor

    config_path = 'projects/configs/bevformer/bevformer_tiny.py'
    config = Config.fromfile(config_path)
    import_plugin(config, config_path)
    config.data.test.ann_file = config.data.train.ann_file
    config.data.test.test_mode = True
    dataset = build_dataset(config.data.test)
    indices = select_indices(dataset.data_infos, args.count)
    validation = json.loads((BEVFORMER / 'golden_tensors_fp32'
                             / 'fcbccedd61424f1b85dcbf8f897f9754_3e8750f3'
                             / 'sequence.json').read_text())
    held_out = {frame['sample_token'] for frame in validation['frames']}
    validation_scenes = {validation['scene_token']}
    if any(dataset.data_infos[index]['token'] in held_out or
           dataset.data_infos[index]['scene_token'] in validation_scenes
           for index in indices):
        raise RuntimeError('Calibration overlaps the FP32 validation Scene')
    args.output.mkdir(parents=True)
    records = []
    for number, index in enumerate(indices):
        info = dataset.data_infos[index]
        image = pipeline_image_tensor(dataset[index]).numpy()
        if image.shape != (6, 3, 480, 800) or image.dtype != np.float32:
            raise ValueError('Unexpected preprocessed image shape/dtype: {} {}'.format(
                image.shape, image.dtype))
        image = np.ascontiguousarray(image)
        filename = 'frame_{:04d}.npz'.format(number)
        np.savez_compressed(str(args.output / filename), images=image)
        records.append({
            'dataset_index': index, 'sample_token': info['token'],
            'scene_token': info['scene_token'], 'shape': list(image.shape),
            'dtype': str(image.dtype), 'sha256': sha256_bytes(image.tobytes()),
            'file': filename,
        })
        if (number + 1) % 16 == 0:
            print('Exported {}/{}'.format(number + 1, args.count), flush=True)
    manifest = {
        'source': 'BEVFormer CustomNuScenesDataset train annotations + test_pipeline',
        'config': str(BEVFORMER / config_path),
        'annotation': str(BEVFORMER / config.data.test.ann_file),
        'selection': 'sorted scene tokens; evenly spaced frames per scene',
        'count': len(records), 'scene_count': len({r['scene_token'] for r in records}),
        'held_out_validation_scene': sorted(validation_scenes),
        'frames': records,
    }
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('Manifest:', args.output / 'manifest.json')


if __name__ == '__main__':
    main()
