"""Extract calibrated Base ResNet INT8 scales for the legacy ONNX exporter."""
import argparse
import json
from pathlib import Path

import modelopt.torch.opt as mto
import torch
from modelopt.torch.quantization.nn import TensorQuantizer

from .backbone import BaseBackbone


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    model = mto.restore(BaseBackbone(), args.checkpoint, map_location='cpu')
    scales = {}
    for name, module in model.named_modules():
        if not isinstance(module, TensorQuantizer) or not module.is_enabled:
            continue
        layer, kind = name.rsplit('.', 1)
        if '.conv_offset' in layer or kind not in ('input_quantizer', 'weight_quantizer'):
            raise ValueError(f'Unexpected quantizer {name}')
        amax = module.amax
        if amax is None or not torch.isfinite(amax).all() or not (amax > 0).all():
            raise ValueError(f'Invalid amax for {name}')
        parent = model.get_submodule(layer)
        expected = 1 if kind == 'input_quantizer' else parent.out_channels
        if module.num_bits != 8 or module.maxbound != 127 or amax.numel() != expected:
            raise ValueError(f'Unexpected quantization parameters for {name}')
        scale = (amax.flatten() / 127).tolist()
        scales.setdefault('img_backbone.' + layer, {})[kind] = scale
    if len(scales) != 78 or any(len(entry) != 2 for entry in scales.values()):
        raise ValueError('Expected input and weight scales for 78 ordinary convolutions')
    with args.output.open('x') as stream:
        json.dump(scales, stream, indent=2, allow_nan=False)
    print(f'Exported 156 quantizer scales to {args.output}')


if __name__ == '__main__':
    main()
