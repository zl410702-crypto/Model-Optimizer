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
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    graph = gs.import_onnx(onnx.load(str(args.source)))
    before = len(graph.nodes)
    graph.fold_constants(fold_shapes=True).cleanup()
    model = gs.export_onnx(graph)
    counts = Counter((node.domain, node.op_type) for node in model.graph.node)
    if counts[('', 'QuantizeLinear')] != 106 or counts[('', 'DequantizeLinear')] != 106:
        raise RuntimeError('Expected 106 ResNet Q/DQ pairs')
    if counts[('bevformer', 'MSDeformableAttention')] != 12:
        raise RuntimeError('Expected 12 MSDeformableAttention nodes')
    if any('/img_backbone/' not in node.name for node in model.graph.node
           if node.op_type in ('QuantizeLinear', 'DequantizeLinear')):
        raise RuntimeError('Q/DQ outside img_backbone')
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
             'quantize_linear': 106, 'dequantize_linear': 106,
             'custom_attention': 12, 'dynamic_slice_axes': 0,
             'onnx_checker': 'PASS'}
    args.output.with_suffix('.audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
