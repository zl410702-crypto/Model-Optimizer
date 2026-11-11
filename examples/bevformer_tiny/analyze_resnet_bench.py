"""Analyze bench_engine JSON outputs: conv speedups and bottleneck shares."""

import argparse
import json
import re
from pathlib import Path

CONV_PATTERN = re.compile(r'/model/img_backbone/[^ +]*/Conv')


def conv_key(name):
    match = CONV_PATTERN.search(name)
    return match.group(0) if match else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bench-dir', type=Path, required=True)
    args = parser.parse_args()
    pairs = (('stateful', 'int8_stateful.json', 'fp32_stateful.json'),
             ('first-frame', 'int8_first.json', 'fp32_first.json'))
    summary = {}
    for label, int8_name, fp32_name in pairs:
        int8 = json.loads((args.bench_dir / int8_name).read_text())
        fp32 = json.loads((args.bench_dir / fp32_name).read_text())
        int8_convs = {key: layer for layer in int8['layers']
                      if (key := conv_key(layer['name']))}
        fp32_convs = {key: layer for layer in fp32['layers']
                      if (key := conv_key(layer['name']))}
        common = sorted(set(int8_convs) & set(fp32_convs))
        rows = []
        for key in common:
            int8_ms = int8_convs[key]['avg_ms']
            fp32_ms = fp32_convs[key]['avg_ms']
            rows.append({'conv': key.replace('/model/img_backbone/', ''),
                         'int8_ms': int8_ms, 'fp32_ms': fp32_ms,
                         'speedup': fp32_ms / int8_ms if int8_ms > 0 else 0.0})
        rows.sort(key=lambda item: item['speedup'])
        faster = [row for row in rows if row['speedup'] > 1.3]
        def category_total(layers, pattern):
            return sum(layer['avg_ms'] for layer in layers
                       if re.search(pattern, layer['name']))
        int8_plugin = category_total(int8['layers'], r'PluginV2|deformable')
        int8_total = sum(layer['avg_ms'] for layer in int8['layers'])
        summary[label] = {
            'end_to_end_ms': {'int8': int8['clean_avg_ms'],
                              'fp32': fp32['clean_avg_ms'],
                              'speedup': fp32['clean_avg_ms'] / int8['clean_avg_ms']},
            'conv_matched': len(common),
            'conv_faster_1.3x': len(faster),
            'conv_speedup_median': sorted(row['speedup'] for row in rows)[
                len(rows) // 2] if rows else 0.0,
            'slowest_int8_layers': sorted(int8['layers'],
                                          key=lambda layer: -layer['avg_ms'])[:8],
            'plugin_share_pct': 100.0 * int8_plugin / int8_total,
        }
    print(json.dumps(summary, indent=2))
    (args.bench_dir / 'analysis.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
