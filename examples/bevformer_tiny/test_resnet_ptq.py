"""Guard the ResNet-only quantization boundary on the actual ModelOpt API."""

import unittest

import modelopt.torch.quantization as mtq
from modelopt.torch.quantization.nn import TensorQuantizer

from .inference_only.model import BEVFormerTiny
from .run_resnet_ptq import quantization_config, resnet_conv_names


class ResNetQuantizationBoundaryTest(unittest.TestCase):
    def test_only_resnet_conv_quantizers_are_enabled(self):
        model = BEVFormerTiny().eval()
        names = resnet_conv_names(model)
        config = quantization_config(names)
        config['algorithm'] = None
        quantized = mtq.quantize(model, config)
        enabled = {name for name, module in quantized.named_modules()
                   if isinstance(module, TensorQuantizer) and module.is_enabled}
        expected = {name + '.' + suffix for name in names
                    for suffix in ('input_quantizer', 'weight_quantizer')}
        self.assertEqual(enabled, expected)
        self.assertEqual(len(enabled), 106)
        self.assertFalse(any(name.startswith('img_neck.') for name in enabled))
        self.assertFalse(any(name.startswith('pts_bbox_head.') for name in enabled))


if __name__ == '__main__':
    unittest.main()
