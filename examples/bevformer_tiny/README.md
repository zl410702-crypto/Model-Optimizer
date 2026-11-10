# BEVFormer-tiny independent FP32 inference

This example contains the checkpoint-compatible, pure PyTorch BEVFormer-tiny
inference model copied from `BEVFormer/tools/inference_only` at commit `c6348b2`.
The model itself does not import OpenMMLab. FP32 inference does not enable
quantization.

From the Model-Optimizer repository root, run with the `modelopt041` Python:

```bash
/data/conda_envs/modelopt041/bin/python -m examples.bevformer_tiny.run_fp32 \
  --checkpoint /data/bevformer/checkpoints/bevformer_tiny_epoch_24.pth \
  --reference ../BEVFormer/golden_tensors_fp32/fcbccedd61424f1b85dcbf8f897f9754_3e8750f3
```

The runner loads all 643 checkpoint entries with `strict=True`, disables TF32,
and passes its own `bev_embed` to the next frame. It writes per-frame
MaxAE/MAE/MSE for C5, FPN, BEV, raw detection outputs, and decoded detections
to `outputs/bevformer_tiny_fp32_alignment.json`.

The checkpoint and reference tensors are external inputs. The original
BEVFormer source, Golden environment, and historical Golden files remain in
the sibling `BEVFormer` repository.

## ResNet50-only INT8 PTQ

This experiment enables ModelOpt input and weight INT8 quantizers for the 53
`img_backbone.*` Conv2d modules, including downsample convolutions. The FPN,
transformer, detection head, BatchNorm, ReLU, and residual additions remain
floating point. It uses per-output-channel weights, per-tensor activations,
and ModelOpt `max` calibration.

Export 128 train-annotation frames, sampled evenly over eight Scenes, with
the original BEVFormer **test** preprocessing. Use the old BEVFormer environment
from the Model-Optimizer repository root:

```bash
/data/conda_envs/bevformer/bin/python examples/bevformer_tiny/export_calibration_images.py
```

Then run PTQ in the ModelOpt 0.41.0 environment:

```bash
/data/conda_envs/modelopt041/bin/python -m examples.bevformer_tiny.run_resnet_ptq
```

The compressed calibration images remain local under
`outputs/bevformer_tiny_resnet_calibration_images/`. The PTQ runner checks
their hashes, calibrates ResNet only, verifies the exact enabled Quantizer
names and scales, then evaluates all three held-out FP32 reference frames
with reference `prev_bev` and model feedback. It saves a ModelOpt checkpoint
and `report.json` under `outputs/bevformer_tiny_resnet_int8/`. The report
measures ModelOpt fake quantization in PyTorch; it does not measure TensorRT
INT8 kernels or ONNX export.

To evaluate detection metrics on all 81 nuScenes-mini validation frames, run:

```bash
/data/conda_envs/bevformer/bin/python -m examples.bevformer_tiny.export_map_inputs
/data/conda_envs/modelopt041/bin/python -m examples.bevformer_tiny.run_resnet_map
/data/conda_envs/bevformer/bin/python -m examples.bevformer_tiny.evaluate_resnet_map
```

The inputs, predictions, official evaluation JSON, and metric comparison are
saved under `outputs/bevformer_tiny_resnet_map/`. These scripts refuse to
overwrite existing inputs or predictions. The measured accuracy and limits
are recorded in `RESNET_INT8_PTQ_REPORT.md`.

Export first-frame and Stateful models with ResNet Q/DQ and 12 custom
`bevformer::MSDeformableAttention` nodes in each graph:

```bash
/data/conda_envs/modelopt041/bin/python -m examples.bevformer_tiny.export_resnet_onnx \
  --first-frame --output outputs/bevformer_tiny_resnet_onnx/first_frame.onnx
/data/conda_envs/modelopt041/bin/python -m examples.bevformer_tiny.export_resnet_onnx \
  --output outputs/bevformer_tiny_resnet_onnx/stateful.onnx
/data/conda_envs/modelopt041/bin/python -m examples.bevformer_tiny.prepare_resnet_trt_onnx \
  outputs/bevformer_tiny_resnet_onnx/first_frame.onnx \
  outputs/bevformer_tiny_resnet_onnx/first_frame_prepared.onnx
/data/conda_envs/modelopt041/bin/python -m examples.bevformer_tiny.prepare_resnet_trt_onnx \
  outputs/bevformer_tiny_resnet_onnx/stateful.onnx \
  outputs/bevformer_tiny_resnet_onnx/stateful_prepared.onnx
```

The export defaults to CPU tracing because GPU legacy tracing crashed in the
current environment. The graph uses opset 16 for the history rotation
`GridSample` node. The export-only fixed-query SCA path handles changing
camera visibility. `prepare_resnet_trt_onnx.py` folds constants and verifies
Q/DQ scope, Plugin count, and static Slice axes for PC TensorRT 8.5.3.
The TensorRT builder source is `build_resnet_int8_engine.cpp`; it requires
TensorRT headers/libraries and the existing x86 MSDeformableAttention Plugin.
The 81-frame Engine runner is `run_resnet_engine_map.py` and the same
`evaluate_resnet_map.py --engine-only` computes Engine mAP/NDS. The current
PC results and remaining alignment risk are in `RESNET_INT8_PTQ_REPORT.md`.
ONNX Runtime cannot execute the custom Attention nodes without its own
registered operator implementation.
