"""Fold export-time constants and check the PC TensorRT ONNX contract."""

import argparse
import json
from collections import Counter
from pathlib import Path

import onnx
import onnx_graphsurgeon as gs

from .run_fp32 import file_sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--qdq-count', type=int, default=106,
                        help='expected QuantizeLinear/DequantizeLinear pairs')
    parser.add_argument('--qdq-scope', default='img_backbone',
                        help='comma-separated module prefixes all Q/DQ must live under')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    graph = gs.import_onnx(onnx.load(str(args.source)))
    before = len(graph.nodes)
    graph.fold_constants(fold_shapes=True).cleanup()
    model = gs.export_onnx(graph)
    counts = Counter((node.domain, node.op_type) for node in model.graph.node)
    if (counts[('', 'QuantizeLinear')] != args.qdq_count
            or counts[('', 'DequantizeLinear')] != args.qdq_count):
        raise RuntimeError('Expected {} Q/DQ pairs; found {}/{}'.format(
            args.qdq_count, counts[('', 'QuantizeLinear')],
            counts[('', 'DequantizeLinear')]))
    if counts[('bevformer', 'MSDeformableAttention')] != 12:
        raise RuntimeError('Expected 12 MSDeformableAttention nodes')
    scopes = tuple('/{}/'.format(prefix.replace('.', '/'))
                   for prefix in args.qdq_scope.split(','))
    if any(not any(scope in node.name for scope in scopes)
           for node in model.graph.node
           if node.op_type in ('QuantizeLinear', 'DequantizeLinear')):
        raise RuntimeError('Q/DQ outside {}'.format(args.qdq_scope))
    producers = {name: node for node in model.graph.node for name in node.output}
    initializers = {item.name for item in model.graph.initializer}
    dynamic_axes = [node.name for node in model.graph.node
                    if node.op_type == 'Slice' and len(node.input) > 3
                    and node.input[3] and node.input[3] not in initializers
                    and (node.input[3] not in producers or
                         producers[node.input[3]].op_type != 'Constant')]
    if dynamic_axes:
        raise RuntimeError('TensorRT 8.5 cannot parse dynamic Slice axes: {}'.format(
            dynamic_axes[:8]))
    onnx.checker.check_model(model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(args.output))
    audit = {'source': str(args.source), 'source_sha256': file_sha256(args.source),
             'output': str(args.output), 'output_sha256': file_sha256(args.output),
             'nodes_before': before, 'nodes_after': len(graph.nodes),
             'quantize_linear': args.qdq_count,
             'dequantize_linear': args.qdq_count,
             'custom_attention': 12, 'dynamic_slice_axes': 0,
             'onnx_checker': 'PASS'}
    args.output.with_suffix('.audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
