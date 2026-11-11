"""Strip ResNet Q/DQ pairs from a prepared ONNX to make the FP32 twin.

The FP32 engine baseline for the speed comparison must come from the same
graph as the INT8 engine, so the only difference is quantization. This script
removes every QuantizeLinear/DequantizeLinear pair by reconnecting the
QuantizeLinear input directly to the DequantizeLinear consumers.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import onnx
import onnx_graphsurgeon as gs

from .run_fp32 import file_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    graph = gs.import_onnx(onnx.load(str(args.source)))
    before = Counter((node.domain or '', node.op) for node in graph.nodes)
    pairs = before[('', 'QuantizeLinear')]
    if pairs == 0 or pairs != before[('', 'DequantizeLinear')]:
        raise RuntimeError('Expected paired Q/DQ, found {}/{}'.format(
            pairs, before[('', 'DequantizeLinear')]))

    quantized = [node for node in graph.nodes if node.op == 'DequantizeLinear']
    for dequant in quantized:
        producer = dequant.inputs[0].inputs[0]
        if producer.op != 'QuantizeLinear':
            raise RuntimeError('DequantizeLinear {} input is not QuantizeLinear'.format(
                dequant.name))
        source_tensor = producer.inputs[0]
        for consumer in list(dequant.outputs[0].outputs):
            consumer.inputs = [source_tensor if item is dequant.outputs[0] else item
                               for item in consumer.inputs]
        graph.nodes.remove(producer)
        graph.nodes.remove(dequant)
    graph.cleanup().toposort()
    model = gs.export_onnx(graph)
    counts = Counter((node.domain, node.op_type) for node in model.graph.node)
    if counts[('', 'QuantizeLinear')] or counts[('', 'DequantizeLinear')]:
        raise RuntimeError('Q/DQ remain after stripping')
    if counts[('bevformer', 'MSDeformableAttention')] != 12:
        raise RuntimeError('Expected 12 MSDeformableAttention nodes')
    onnx.checker.check_model(model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(args.output))
    audit = {'source': str(args.source), 'source_sha256': file_sha256(args.source),
             'output': str(args.output), 'output_sha256': file_sha256(args.output),
             'nodes_before': sum(before.values()), 'nodes_after': len(model.graph.node),
             'stripped_pairs': pairs, 'quantize_linear': 0, 'dequantize_linear': 0,
             'custom_attention': 12, 'onnx_checker': 'PASS'}
    args.output.with_suffix('.audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
