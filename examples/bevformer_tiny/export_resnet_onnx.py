"""Export calibrated ResNet INT8 Q/DQ BEVFormer with custom attention nodes."""

import argparse
import json
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import modelopt.torch.opt as mto
import onnx
import numpy as np
import torch
from torch import nn

from .inference_only import deformable_attention
from .inference_only import decoder_cross_attention, spatial_cross_attention
from .inference_only import temporal_self_attention
from .inference_only.model import BEVFormerTiny
from .run_fp32 import DEFAULT_REFERENCE, REPO, file_sha256
from .static_sca_export import static_sca


class AttentionExport(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, spatial_shapes, level_start_index,
                sampling_locations, attention_weights, im2col_step):
        return deformable_attention.multi_scale_deformable_attention(
            value, spatial_shapes, level_start_index, sampling_locations,
            attention_weights, im2col_step)

    @staticmethod
    def symbolic(g, value, spatial_shapes, level_start_index,
                 sampling_locations, attention_weights, im2col_step):
        spatial_shapes = g.op('Cast', spatial_shapes, to_i=6)
        level_start_index = g.op('Cast', level_start_index, to_i=6)
        return g.op('bevformer::MSDeformableAttention', value, spatial_shapes,
                    level_start_index, sampling_locations, attention_weights,
                    im2col_step_i=int(im2col_step))


def export_attention(*args, **kwargs):
    if kwargs:
        raise ValueError('Unexpected deformable attention keyword arguments')
    return AttentionExport.apply(*args)


@contextmanager
def attention_symbolic():
    modules = (temporal_self_attention, spatial_cross_attention,
               decoder_cross_attention)
    originals = [module.multi_scale_deformable_attention for module in modules]
    try:
        for module in modules:
            module.multi_scale_deformable_attention = export_attention
        yield
    finally:
        for module, original in zip(modules, originals):
            module.multi_scale_deformable_attention = original


class StatefulExport(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images, prev_bev, can_bus, shift, lidar2img):
        result = self.model(images, can_bus, lidar2img, images.shape[-2:],
                            prev_bev=prev_bev, shift=shift)
        return (result['all_cls_scores'], result['all_bbox_preds'],
                result['bev_embed'])


class FirstFrameExport(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images, can_bus, lidar2img):
        result = self.model(images, can_bus, lidar2img, images.shape[-2:],
                            prev_bev=None)
        return (result['all_cls_scores'], result['all_bbox_preds'],
                result['bev_embed'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ptq', type=Path,
                        default=REPO / 'outputs/bevformer_tiny_resnet_int8/modelopt_resnet_int8.pth')
    parser.add_argument('--reference', type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument('--output', type=Path,
                        default=REPO / 'outputs/bevformer_tiny_resnet_onnx/bevformer_tiny_resnet_int8_stateful.onnx')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--first-frame', action='store_true')
    parser.add_argument('--qdq-count', type=int, default=106,
                        help='expected QuantizeLinear/DequantizeLinear pairs')
    parser.add_argument('--qdq-scope', default='img_backbone',
                        help='comma-separated module prefixes all Q/DQ must live under')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report = json.loads((args.ptq.parent / 'report.json').read_text())
    if file_sha256(args.ptq) != report['modelopt_checkpoint_sha256']:
        raise ValueError('PTQ checkpoint hash mismatch')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device(args.device)
    if device.type == 'cpu':
        torch.set_num_threads(4)
    model = mto.restore(BEVFormerTiny(), args.ptq).to(device).eval()
    base = args.reference / ('frame_000' if args.first_frame else 'frame_001')
    image = torch.from_numpy(np.load(base / 'input/images.npy')[None].copy()).to(device)
    can = torch.from_numpy(np.load(base / 'input/can_bus.npy')).to(device)
    lidar = torch.from_numpy(np.load(base / 'input/lidar2img.npy')).to(device)
    if args.first_frame:
        wrapper = FirstFrameExport(model).eval()
        inputs = (image, can, lidar)
        input_names = ['images', 'can_bus', 'lidar2img']
    else:
        previous = torch.from_numpy(np.load(
            args.reference / 'frame_000/bev/final_bev.npy')).to(device)
        shift = torch.from_numpy(np.load(base / 'temporal/shift.npy')).to(device)
        wrapper = StatefulExport(model).eval()
        inputs = (image, previous, can, shift, lidar)
        input_names = ['images', 'prev_bev', 'can_bus', 'shift', 'lidar2img']
    transformer = model.pts_bbox_head.transformer
    original_use_can_bus = transformer.use_can_bus
    transformer.use_can_bus = float(original_use_can_bus)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with torch.no_grad(), attention_symbolic(), static_sca(model):
            torch.onnx.export(wrapper, inputs,
                              str(args.output), opset_version=16,
                              input_names=input_names,
                              output_names=['all_cls_scores', 'all_bbox_preds', 'bev_embed'],
                              do_constant_folding=False, dynamo=False)
    finally:
        transformer.use_can_bus = original_use_can_bus
    graph = onnx.load(str(args.output), load_external_data=False)
    onnx.checker.check_model(str(args.output))
    counts = Counter((node.domain, node.op_type) for node in graph.graph.node)
    custom = [node for node in graph.graph.node
              if node.domain == 'bevformer' and node.op_type == 'MSDeformableAttention']
    if len(custom) != 12:
        raise RuntimeError('Expected 12 custom Attention nodes; found {}'.format(len(custom)))
    if any(len(node.input) != 5 for node in custom):
        raise RuntimeError('Custom Attention input contract mismatch')
    qdq = [node for node in graph.graph.node
           if node.op_type in ('QuantizeLinear', 'DequantizeLinear')]
    if (counts[('', 'QuantizeLinear')] != args.qdq_count
            or counts[('', 'DequantizeLinear')] != args.qdq_count):
        raise RuntimeError('Expected exactly {} Q/DQ pairs; found {}/{}'.format(
            args.qdq_count, counts[('', 'QuantizeLinear')],
            counts[('', 'DequantizeLinear')]))
    scopes = tuple('/{}/'.format(prefix.replace('.', '/'))
                   for prefix in args.qdq_scope.split(','))
    if any(not any(scope in node.name for scope in scopes) for node in qdq):
        raise RuntimeError('Q/DQ found outside {}'.format(args.qdq_scope))
    if [x.name for x in graph.graph.input] != input_names:
        raise RuntimeError('Unexpected ONNX inputs')
    audit = {'model': str(args.output), 'model_sha256': file_sha256(args.output),
             'export_device': args.device,
             'first_frame': args.first_frame, 'static_spatial_cross_attention': True,
             'opset': 16, 'custom_attention_nodes': len(custom),
             'quantize_linear': counts[('', 'QuantizeLinear')],
             'dequantize_linear': counts[('', 'DequantizeLinear')],
             'grid_sample_nodes': counts[('', 'GridSample')],
             'qdq_outside_backbone': 0,
             'inputs': [x.name for x in graph.graph.input],
             'outputs': [x.name for x in graph.graph.output],
             'onnx_checker': 'PASS',
             'ptq_checkpoint_sha256': report['modelopt_checkpoint_sha256']}
    args.output.with_suffix('.audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == '__main__':
    main()
