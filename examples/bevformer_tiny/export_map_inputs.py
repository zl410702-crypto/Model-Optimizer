"""Export all nuScenes-mini validation inputs with the original test pipeline."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[2]
SOURCE = REPO.parent / 'BEVFormer'


def shift_from_can_bus(can_bus):
    dx, dy = np.asarray(can_bus[:2], dtype=np.float64)
    ego = can_bus[-2] / np.pi * 180.0
    length = np.sqrt(dx ** 2 + dy ** 2)
    angle = np.arctan2(dy, dx) / np.pi * 180.0
    bev_angle = ego - angle
    return np.asarray([[length * np.sin(bev_angle / 180.0 * np.pi) / 102.4,
                        length * np.cos(bev_angle / 180.0 * np.pi) / 102.4]],
                      dtype=np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path,
                        default=REPO / 'outputs/bevformer_tiny_resnet_map/inputs')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    os.chdir(SOURCE)
    sys.path[:0] = [str(SOURCE), str(SOURCE / 'tools')]
    from mmcv import Config
    from mmdet3d.datasets import build_dataset
    from run_golden_sample import (import_plugin, pipeline_image_tensor,
                                   validate_pipeline_item)
    config_path = 'projects/configs/bevformer/bevformer_tiny.py'
    config = Config.fromfile(config_path)
    import_plugin(config, config_path)
    config.data.test.test_mode = True
    dataset = build_dataset(config.data.test)
    args.output.mkdir(parents=True)
    records = []
    previous_scene = None
    previous_position = None
    previous_angle = None
    for index, info in enumerate(dataset.data_infos):
        data = dataset[index]
        _, meta = validate_pipeline_item(data, info, info['token'])
        image = np.ascontiguousarray(pipeline_image_tensor(data).numpy())
        if image.shape != (6, 3, 480, 800) or image.dtype != np.float32:
            raise ValueError('Unexpected image shape/dtype at {}'.format(index))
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
        filename = 'frame_{:04d}.npz'.format(index)
        np.savez_compressed(str(args.output / filename), images=image,
                            can_bus=can.astype(np.float32)[None],
                            lidar2img=lidar, shift=shift_from_can_bus(can))
        records.append({'index': index, 'token': info['token'],
                        'scene_token': info['scene_token'], 'file': filename,
                        'image_sha256': hashlib.sha256(image.tobytes()).hexdigest()})
        if (index + 1) % 10 == 0:
            print('Exported {}/{}'.format(index + 1, len(dataset)), flush=True)
    manifest = {'count': len(records), 'scenes': len(set(r['scene_token'] for r in records)),
                'source': config_path, 'annotation': config.data.test.ann_file,
                'frames': records}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('Exported', manifest['count'], 'frames from', manifest['scenes'], 'scenes')


if __name__ == '__main__':
    main()
