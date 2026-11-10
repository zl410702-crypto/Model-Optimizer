# BEVFormer-tiny ResNet50 INT8 PTQ 实测

## 范围与数据

- 运行环境：ModelOpt 0.41.0，PyTorch 2.8.0+cu128，RTX 4060 Laptop；`model.eval()`、FP32 输入、禁用 Autocast/TF32。
- 原始 Checkpoint 的 643 项先 `strict=True` 加载。ModelOpt `mtq.quantize` 只对 `img_backbone.*` 的 **53 个 Conv2d** 启用 input/weight Quantizer，共 **106 个**；权重按输出通道 INT8，激活按 Tensor INT8，`max` 标定。FPN、BN、ReLU、残差加法、Transformer、检测头均未启用 Quantizer。
- 从 nuScenes 训练标注的 **8 个 Scene 各取 16 帧**，共 128 帧，用原 BEVFormer **test_pipeline** 生成六相机 FP32 图像。验证用的三帧来自独立 Scene，未参与标定。样本 token、Scene、输入 SHA256 见 `outputs/bevformer_tiny_resnet_calibration_images/manifest.json`。
- 标定回调只运行 ResNet。验证运行完整模型，分别使用 Reference `prev_bev` 和模型上一帧输出反馈。报告 JSON 在 `outputs/bevformer_tiny_resnet_int8/report.json`，ModelOpt 量化状态在同目录 `modelopt_resnet_int8.pth`。

## 三帧 Stateful 反馈结果

表中为相对关闭 TF32 的原 FP32 Reference 的 **MaxAE**。量化前在 ModelOpt 环境同输入的三帧 C5 MaxAE ≤ 8.23e-6、FPN ≤ 2.77e-5、BEV ≤ 2.52e-5、分类 logits ≤ 3.17e-4。

| Tensor | Frame0 | Frame1 | Frame2 |
|---|---:|---:|---:|
| ResNet C5 | 1.3213 | 1.4820 | 1.1285 |
| FPN 输出，FPN 本身保持浮点 | 2.8521 | 2.5445 | 2.1861 |
| 最终 BEV | 0.5502 | 0.6524 | 0.8289 |
| 分类 logits | 10.0099 | 2.9401 | 3.7935 |
| 回归输出 | 2.8621 | 2.6745 | 2.4385 |
| Top-300 query/class 集合重合 | 286/300 | 290/300 | 283/300 |

各 Tensor 的 MAE/MSE 与 Reference 历史单步对照见报告 JSON。不同 query/class 的检测框不能按排序位置直接计算坐标误差，因此这里报告 raw 回归 Tensor 误差和 Top-300 集合重合度。

## nuScenes-mini 验证集 mAP/NDS

原 BEVFormer `test_pipeline` 导出 `v1.0-mini` 验证集全部 **81 帧、2 个 Scene**。FP32 与量化模型使用同一输入、同一原始 Checkpoint，均关闭 TF32/Autocast，各自独立传递 `prev_bev`，切换 Scene 时重置状态。历史 FP32 Golden 对应的前三帧，其 image、CAN、`lidar2img`、`shift` 与本次输入逐项完全一致（MaxAE 均为 0）。检测结果由原项目 `CustomNuScenesDataset.evaluate` 调用 nuScenes `mini_val` 评估器。

| 指标 | FP32 | ResNet INT8 fake quant | 差值 |
|---|---:|---:|---:|
| mAP | 0.24305 | 0.24741 | +0.00437 |
| NDS | 0.30082 | 0.30513 | +0.00431 |

逐类平均 AP：car 0.4468→0.4469，truck 0.3683→0.3865，bus 0.5252→0.5311，pedestrian 0.4236→0.4237，motorcycle 0.2764→0.2792，bicycle 0.0778→0.0733，traffic_cone 0.3124→0.3335。trailer、construction_vehicle、barrier 在两组均为 0。完整按距离分解的 AP、TP 错误和差值见 `outputs/bevformer_tiny_resnet_map/metrics_comparison.json`；原始预测和评估 JSON 保存在该目录。

这说明在 **mini_val 这 81 帧** 上，当前 ResNet-only fake quant 没有出现 mAP/NDS 下降；量化后的轻微上升不代表量化改善了精度，不能外推到完整 nuScenes val 或其他场景。PC TensorRT Engine 结果见下文。

## 诊断与结论

- Quantizer 启用名单与预期完全一致，FPN 和 Transformer 的启用数为 0。所有启用 Quantizer 均有有限 `amax`；ModelOpt Checkpoint 可恢复，Frame0 恢复推理的 BEV MaxAE 与保存时相同。
- 首层 ResNet 输入 Quantizer 的 `amax=2.64`，三帧验证图像的绝对最大值也为 2.64。即使在标定集本身的一帧，同环境 FP32 与量化模型的 C5/FPN MaxAE 仍为 1.3304/1.9898。大误差在图像编码阶段已产生，不能解释为跨 PyTorch 版本 FP32 误差，也不能仅归因于验证集首层输入超出标定范围。
- 这是 **ModelOpt PyTorch fake quant** 的首次 ResNet-only PTQ 实验，证明配置、标定、81 帧 Stateful 推理、nuScenes-mini mAP/NDS 评估及量化状态保存/恢复流程可执行。PC TensorRT Engine 已构建并评估，结果见下文；实际 INT8 Kernel 覆盖率和延迟仍未验证。
- 当前环境提示缺少 Ninja，`modelopt_cuda_ext` 未加载并回退到 CPU 实现；本轮只把数值结果作为结论，不把运行时间当作目标平台性能。
- 后续优先排查 Engine 与 ModelOpt fake quant 的单帧输出差异，再在完整验证集复核 mAP/NDS。调整应形成新实验，不覆盖本次报告或 FP32 Golden。

## ONNX 导出

从同一 ModelOpt Checkpoint 导出首帧和后续帧两张图。两图均通过 `onnx.checker`，各有 12 个五输入 `bevformer::MSDeformableAttention`、106 对 ResNet Q/DQ。后续帧图输入为 `images`、`prev_bev`、`can_bus`、`shift`、`lidar2img`；首帧图输入为 `images`、`can_bus`、`lidar2img`。输出均为分类、回归和 BEV。导出时使用固定 query 的 SCA 路径，避免将某帧的相机可见 query 索引固定在 ONNX 中。同一帧量化 PyTorch 对比：BEV MaxAE 4.17e-6，分类 MaxAE 2.67e-5，回归 MaxAE 3.44e-5。

导出使用 CPU tracing，因当前环境的 GPU legacy tracing 在量化 ResNet 子图上发生 segmentation fault。采用 **opset 16**，因为 PyTorch 2.8 legacy exporter 对 history rotation 的 `GridSample` 不支持 opset 13。使用 `prepare_resnet_trt_onnx.py` 折叠常量并确认不存在动态 Slice axes 后，可交给 PC TensorRT 8.5.3 Parser。最初未经固定 SCA 的 `bevformer_tiny_resnet_int8_stateful.onnx` 仅保留为调试产物，不用于跨帧评估。

## PC TensorRT Engine 精度

在 RTX 4060 Laptop 上，TensorRT 8.5.3 Parser 成功解析首帧和后续帧 Q/DQ 图，均创建 **12 个 PluginV2 层**。构建工具使用 `kINT8` 和现有 x86 `MSDeformableAttention` Plugin；先前 FP32-only 工具因未配置 INT8 flag 而拒绝构建。两份 Engine 分别约 84 MB 和 71 MB。81 帧按 Scene 重置状态，后续帧传入上一帧 Engine `bev_embed`，再用原项目 nuScenes `mini_val` 评估器计算：

| 指标 | FP32 PyTorch | ModelOpt fake quant | PC TensorRT Engine |
|---|---:|---:|---:|
| mAP | 0.24305 | 0.24741 | 0.24592 |
| NDS | 0.30082 | 0.30513 | 0.30287 |

相对 FP32，Engine mAP +0.00288、NDS +0.00204；相对 fake quant，分别 -0.00149、-0.00227。完整指标和原始预测见 `outputs/bevformer_tiny_resnet_map/`。这个结果仅适用于 nuScenes-mini 的 81 帧；尚未确认实际 INT8 Kernel 覆盖率或性能提升。

数值对齐仍有问题：以 Golden Frame1 的相同输入和 FP32 `prev_bev` 比较，Engine 对 ModelOpt PyTorch 的 BEV MaxAE 0.36663、分类 MaxAE 1.10404、回归 MaxAE 1.09393。该差异大于固定 SCA 导出路径自身误差。最初 builder 没有显式关闭 TensorRT TF32；已在源码加入 `clearFlag(kTF32)`，但对应重建未完成，因此不能断言 TF32 是根因，也不能把当前 Engine 认定为严格 FP32 对齐。TensorRT 日志还有 INT64 常量转 INT32 的警告，需进一步核查。未测试 Orin。
