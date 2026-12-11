"""Evaluate saved FP32 and ResNet fake-INT8 predictions with nuScenes-mini."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch


REPO = Path(__file__).resolve().parents[2]
SOURCE = REPO.parent / 'BEVFormer'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path,
                        default=REPO / 'outputs/bevformer_tiny_resnet_map')
    parser.add_argument('--engine-only', action='store_true')
    args = parser.parse_args()
    manifest = json.loads((args.root / 'inputs/manifest.json').read_text())
    os.chdir(SOURCE)
    sys.path.insert(0, str(SOURCE))
    from mmcv import Config
    from mmdet3d.core.bbox import LiDARInstance3DBoxes
    from mmdet3d.datasets import build_dataset
    from tools.run_golden_sample import import_plugin
    config_path = 'projects/configs/bevformer/bevformer_tiny.py'
    config = Config.fromfile(config_path)
    import_plugin(config, config_path)
    config.data.test.test_mode = True
    dataset = build_dataset(config.data.test)
    if len(dataset) != manifest['count']:
        raise ValueError('Dataset length changed')
    if any(info['token'] != record['token'] for info, record in
           zip(dataset.data_infos, manifest['frames'])):
        raise ValueError('Dataset order/token mismatch')
    previous_summary = args.root / 'metrics_comparison.json'
    summary = json.loads(previous_summary.read_text()) if previous_summary.exists() else {}
    modes = [mode for mode in ('fp32', 'resnet_int8', 'resnet_fpn_int8',
                               'transformer_int8', 'transformer_final_int8',
                               'transformer_proj_int8')
             if not args.engine_only and mode not in summary
             and (args.root / 'predictions' / mode).exists()]
    if (args.root / 'predictions/engine/provenance.json').exists() and (
            not args.engine_only or 'engine' not in summary):
        modes.append('engine')
    if (args.root / 'predictions/engine_no_tf32/provenance.json').exists() and (
            not args.engine_only or 'engine_no_tf32' not in summary):
        modes.append('engine_no_tf32')
    if (args.root / 'predictions/engine_fp16/provenance.json').exists() and (
            not args.engine_only or 'engine_fp16' not in summary):
        modes.append('engine_fp16')
    if (args.root / 'predictions/engine_int8_fp16/provenance.json').exists() and (
            not args.engine_only or 'engine_int8_fp16' not in summary):
        modes.append('engine_int8_fp16')
    if (args.root / 'predictions/engine_fpn_int8/provenance.json').exists() and (
            not args.engine_only or 'engine_fpn_int8' not in summary):
        modes.append('engine_fpn_int8')
    if (args.root / 'predictions/engine_transformer_int8/provenance.json').exists() and (
            not args.engine_only or 'engine_transformer_int8' not in summary):
        modes.append('engine_transformer_int8')
    if (args.root / 'predictions/engine_transformer_final/provenance.json').exists() and (
            not args.engine_only or 'engine_transformer_final' not in summary):
        modes.append('engine_transformer_final')
    for mode in modes:
        predictions = []
        for record in manifest['frames']:
            with np.load(args.root / 'predictions' / mode / record['file'],
                         allow_pickle=False) as data:
                boxes = torch.from_numpy(data['boxes'].copy())
                scores = torch.from_numpy(data['scores'].copy())
                labels = torch.from_numpy(data['labels'].copy())
            predictions.append({'pts_bbox': {
                'boxes_3d': LiDARInstance3DBoxes(boxes, box_dim=9),
                'scores_3d': scores, 'labels_3d': labels}})
        prefix = args.root / mode / 'nusc'
        metrics = dataset.evaluate(predictions, jsonfile_prefix=str(prefix))
        summary[mode] = metrics
        print(mode, 'mAP', metrics['pts_bbox_NuScenes/mAP'],
              'NDS', metrics['pts_bbox_NuScenes/NDS'], flush=True)
    summary['delta_resnet_int8_minus_fp32'] = {
        key: summary['resnet_int8'][key] - value
        for key, value in summary['fp32'].items()
        if key in summary['resnet_int8']}
    if 'engine' in summary:
        summary['delta_engine_minus_fp32'] = {
            key: summary['engine'][key] - value
            for key, value in summary['fp32'].items()
            if key in summary['engine']}
    if 'engine_no_tf32' in summary:
        summary['delta_engine_no_tf32_minus_fp32'] = {
            key: summary['engine_no_tf32'][key] - value
            for key, value in summary['fp32'].items()
            if key in summary['engine_no_tf32']}
    if 'engine_fp16' in summary:
        summary['delta_engine_fp16_minus_fp32'] = {
            key: summary['engine_fp16'][key] - value
            for key, value in summary['fp32'].items()
            if key in summary['engine_fp16']}
    if 'engine_int8_fp16' in summary:
        summary['delta_engine_int8_fp16_minus_fp32'] = {
            key: summary['engine_int8_fp16'][key] - value
            for key, value in summary['fp32'].items()
            if key in summary['engine_int8_fp16']}
    if 'resnet_fpn_int8' in summary:
        summary['delta_resnet_fpn_int8_minus_fp32'] = {
            key: summary['resnet_fpn_int8'][key] - value
            for key, value in summary['fp32'].items()
            if key in summary['resnet_fpn_int8']}
    if 'engine_fpn_int8' in summary:
        summary['delta_engine_fpn_int8_minus_fp32'] = {
            key: summary['engine_fpn_int8'][key] - value
            for key, value in summary['fp32'].items()
            if key in summary['engine_fpn_int8']}
    if 'transformer_int8' in summary:
        summary['delta_transformer_int8_minus_fp32'] = {
            key: summary['transformer_int8'][key] - value
            for key, value in summary['fp32'].items()
            if key in summary['transformer_int8']}
    if 'engine_transformer_int8' in summary:
        summary['delta_engine_transformer_int8_minus_fp32'] = {
            key: summary['engine_transformer_int8'][key] - value
            for key, value in summary['fp32'].items()
            if key in summary['engine_transformer_int8']}
    if 'transformer_final_int8' in summary:
        summary['delta_transformer_final_int8_minus_fp32'] = {
            key: summary['transformer_final_int8'][key] - value
            for key, value in summary['fp32'].items()
            if key in summary['transformer_final_int8']}
    if 'transformer_proj_int8' in summary:
        summary['delta_transformer_proj_int8_minus_fp32'] = {
            key: summary['transformer_proj_int8'][key] - value
            for key, value in summary['fp32'].items()
            if key in summary['transformer_proj_int8']}
    if 'engine_transformer_final' in summary:
        summary['delta_engine_transformer_final_minus_fp32'] = {
            key: summary['engine_transformer_final'][key] - value
            for key, value in summary['fp32'].items()
            if key in summary['engine_transformer_final']}
    (args.root / 'metrics_comparison.json').write_text(
        json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
