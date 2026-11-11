"""Re-export the 128 calibration frames with ALL model inputs.

The original calibration export saved only images, which was enough while the
quantization scope was the image encoder. Transformer-scope calibration needs
full-model inputs (relative can_bus, lidar2img, shift), so this script
regenerates the same deterministic frame selection and additionally saves
those fields. Every exported image is verified byte-identical (SHA256) to the
original calibration manifest before anything is written.

Run with the old BEVFormer Python environment, like
export_calibration_images.py.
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
DEFAULT_SOURCE = REPO / 'outputs/bevformer_tiny_resnet_calibration_images'
DEFAULT_OUTPUT = REPO / 'outputs/bevformer_tiny_resnet_calibration_full'

from .export_calibration_images import select_indices  # noqa: E402
from .export_map_inputs import shift_from_can_bus  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.output.exists():
        raise FileExistsError('Refusing to overwrite: {}'.format(args.output))
    reference = json.loads((args.source / 'manifest.json').read_text())
    if reference['count'] != 128:
        raise ValueError('Expected the 128-frame calibration manifest')
    os.chdir(BEVFORMER)
    sys.path.insert(0, str(BEVFORMER))
    sys.path.insert(0, str(BEVFORMER / 'tools'))
    from mmcv import Config
    from mmdet3d.datasets import build_dataset
    from run_golden_sample import import_plugin, pipeline_image_tensor, validate_pipeline_item

    config_path = 'projects/configs/bevformer/bevformer_tiny.py'
    config = Config.fromfile(config_path)
    import_plugin(config, config_path)
    config.data.test.ann_file = config.data.train.ann_file
    config.data.test.test_mode = True
    dataset = build_dataset(config.data.test)
    indices = select_indices(dataset.data_infos, reference['count'])
    if [dataset.data_infos[i]['token'] for i in indices] != [
            record['sample_token'] for record in reference['frames']]:
        raise RuntimeError('Frame selection drifted from the source manifest')
    args.output.mkdir(parents=True)
    records = []
    previous_scene = None
    previous_position = None
    previous_angle = None
    for number, (index, record) in enumerate(zip(indices, reference['frames'])):
        info = dataset.data_infos[index]
        data = dataset[index]
        image = np.ascontiguousarray(pipeline_image_tensor(data).numpy())
        if hashlib.sha256(image.tobytes()).hexdigest() != record['sha256']:
            raise RuntimeError('Image hash mismatch against source manifest at {}'.format(number))
        _, meta = validate_pipeline_item(data, info, info['token'])
        absolute_can = np.asarray(meta['can_bus'], dtype=np.float64).copy()
        can = absolute_can.copy()
        if info['scene_token'] == previous_scene:
            can[:3] -= previous_position
            can[-1] -= previous_angle
        else:
            can[:3] = 0
            can[-1] = 0
        previous_scene = info['scene_token']
        previous_position = absolute_can[:3].copy()
        previous_angle = absolute_can[-1]
        lidar = np.asarray(meta['lidar2img'], dtype=np.float32)[None]
        filename = record['file']
        np.savez_compressed(str(args.output / filename), images=image,
                            can_bus=can.astype(np.float32)[None],
                            lidar2img=lidar, shift=shift_from_can_bus(can))
        records.append({**record, 'file': filename})
        if (number + 1) % 16 == 0:
            print('Exported {}/{}'.format(number + 1, reference['count']), flush=True)
    manifest = dict(reference)
    manifest['source_manifest'] = str(args.source / 'manifest.json')
    manifest['fields'] = ['images', 'can_bus', 'lidar2img', 'shift']
    manifest['can_bus'] = 'relative per scene, same convention as export_map_inputs'
    manifest['frames'] = records
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('Manifest:', args.output / 'manifest.json')


if __name__ == '__main__':
    main()
