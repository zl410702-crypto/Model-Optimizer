"""Calibrate ordinary Base backbone convolutions on the selected training samples."""
import argparse
import json
import subprocess
from pathlib import Path

import modelopt.torch.opt as mto
import modelopt.torch.quantization as mtq
import numpy as np
import torch
from modelopt.torch.quantization.nn import TensorQuantizer

from .backbone import BaseBackbone
from .calibration import base_image, image_groups


def check_resources():
    temp = int(subprocess.check_output([
        'nvidia-smi', '-i', '0', '--query-gpu=temperature.gpu',
        '--format=csv,noheader,nounits']))
    available = next(int(row.split()[1]) for row in Path('/proc/meminfo').read_text().splitlines()
                     if row.startswith('MemAvailable:'))
    if temp >= 84 or available < 3 * 1024**2:
        raise RuntimeError(f'Resource limit reached: GPU {temp} C, RAM {available} KiB')


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('checkpoint', 'selection', 'raw', 'golden-images', 'output'):
        parser.add_argument('--' + arg, required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    check_resources()
    torch.cuda.set_per_process_memory_fraction(0.30)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    groups = image_groups(args.selection, args.raw)
    model = BaseBackbone()
    model.load_official(args.checkpoint)
    model.cuda().eval()
    images = torch.from_numpy(np.load(args.golden_images)).reshape(6, 3, 928, 1600).cuda()
    reference = [t.cpu() for t in model(images)]
    names = [n for n, m in model.named_modules()
             if type(m) is torch.nn.Conv2d and not n.endswith('.conv_offset')]
    if len(names) != 78:
        raise ValueError(f'Unexpected ordinary convolution count {len(names)}')
    config = {'default': {'enable': False}}
    for name in names:
        for suffix, axis in [('input_quantizer', None), ('weight_quantizer', 0)]:
            config[f'{name}.{suffix}'] = dict(enable=True, num_bits=8, axis=axis)

    def calibrate(backbone):
        for index, (_, paths) in enumerate(groups, 1):
            check_resources()
            views = np.stack([base_image(path) for path in paths])
            backbone(torch.from_numpy(views).cuda())
            if index % 10 == 0:
                print(f'Calibrated {index}/{len(groups)}', flush=True)

    model = mtq.quantize(model, dict(quant_cfg=config, algorithm='max'), calibrate)
    enabled = {n: m for n, m in model.named_modules()
               if isinstance(m, TensorQuantizer) and m.is_enabled}
    if set(enabled) != set(config) - {'default'}:
        raise RuntimeError('Enabled quantizers differ from requested scope')
    for name, quantizer in enabled.items():
        if quantizer.amax is None or not quantizer.amax.isfinite().all():
            raise ValueError(f'Invalid amax for {name}')
    errors = {}
    for level, expected, actual in zip(('C3', 'C4', 'C5'), reference, model(images)):
        delta = actual.cpu() - expected
        errors[level] = (delta.norm() / expected.norm()).item()
    report = dict(samples=len(groups), ordinary_convs=names, quantizers=sorted(enabled),
                  relative_l2=errors, golden_images=str(args.golden_images))
    content = json.dumps(report, indent=2, allow_nan=False)
    args.output.mkdir(parents=True)
    mto.save(model, args.output / 'backbone.pth')
    (args.output / 'report.json').write_text(content + '\n')
    print('Golden relative L2', errors, flush=True)


if __name__ == '__main__':
    main()
