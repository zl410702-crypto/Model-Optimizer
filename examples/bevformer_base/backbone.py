"""BEVFormer Base R101-DCN image backbone for the ModelOpt environment."""
import torch
from torch import nn
from torchvision.models import resnet101
from torchvision.ops import deform_conv2d


class _ExportModulatedConv(torch.autograd.Function):
    """Export the fixed Base DCNv2 contract used by the TensorRT plugin."""

    @staticmethod
    def forward(ctx, image, offset, mask, weight):
        return deform_conv2d(image, offset, weight, padding=(1, 1), mask=mask)

    @staticmethod
    def symbolic(graph, image, offset, mask, weight):
        return graph.op(
            'bevformer_trt::ModulatedDeformableConv2dTRT',
            image, offset, mask, weight,
            stride_i=[1, 1], padding_i=[1, 1], dilation_i=[1, 1],
            groups_i=1, deform_groups_i=1,
        ).setType(image.type().with_sizes([
            image.type().sizes()[0], weight.type().sizes()[0],
            *offset.type().sizes()[2:],
        ]))


class ModulatedConv(nn.Module):
    def __init__(self, conv):
        super().__init__()
        self.weight = conv.weight
        self.conv_offset = nn.Conv2d(conv.in_channels, 27, 3, padding=1)

    def forward(self, x):
        offset_mask = self.conv_offset(x)
        offset, mask = offset_mask.split((18, 9), dim=1)
        mask = mask.sigmoid()
        if torch.onnx.is_in_onnx_export():
            return _ExportModulatedConv.apply(x, offset, mask, self.weight)
        return deform_conv2d(x, offset, self.weight, padding=(1, 1), mask=mask)


class BaseBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        net = resnet101(weights=None)
        for name in ('conv1', 'bn1', 'relu', 'maxpool', 'layer1', 'layer2', 'layer3', 'layer4'):
            setattr(self, name, getattr(net, name))
        for stage in (self.layer2, self.layer3, self.layer4):
            stage[0].conv1.stride = (2, 2)  # Caffe-style bottleneck
            stage[0].conv2.stride = (1, 1)
        for stage in (self.layer3, self.layer4):
            for block in stage:
                block.conv2 = ModulatedConv(block.conv2)

    def forward(self, x):
        x = self.layer1(self.maxpool(self.relu(self.bn1(self.conv1(x)))))
        c3 = self.layer2(x)
        c4 = self.layer3(c3)
        return c3, c4, self.layer4(c4)

    def load_official(self, path):
        state = torch.load(path, map_location='cpu', weights_only=False)['state_dict']
        weights = {}
        for name, value in state.items():
            if name.startswith('img_backbone.'):
                name = name[len('img_backbone.'):]
                name = name.replace('.conv2_offset.', '.conv2.conv_offset.')
                weights[name] = value
        self.load_state_dict(weights, strict=True)
