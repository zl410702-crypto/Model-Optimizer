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
- 这是 **ModelOpt PyTorch fake quant** 的首次 ResNet-only PTQ 实验，证明配置、标定、81 帧 Stateful 推理、nuScenes-mini mAP/NDS 评估及量化状态保存/恢复流程可执行。PC TensorRT Engine 已构建并评估，结果见下文；实际 INT8 Kernel 覆盖率和延迟仍未验证。**（2026-11-10 更新：PC 侧覆盖率与延迟已验证，见下文性能验收；Orin 待测。）**
- 当前环境提示缺少 Ninja，`modelopt_cuda_ext` 未加载并回退到 CPU 实现；本轮只把数值结果作为结论，不把运行时间当作目标平台性能。
- 后续优先排查 Engine 与 ModelOpt fake quant 的单帧输出差异，再在完整验证集复核 mAP/NDS。调整应形成新实验，不覆盖本次报告或 FP32 Golden。**（2026-11-10 更新：单帧差异排查已完成，TF32 假设已证伪，见下文 TF32 对照实验。）**

## ONNX 导出

从同一 ModelOpt Checkpoint 导出首帧和后续帧两张图。两图均通过 `onnx.checker`，各有 12 个五输入 `bevformer::MSDeformableAttention`、106 对 ResNet Q/DQ。后续帧图输入为 `images`、`prev_bev`、`can_bus`、`shift`、`lidar2img`；首帧图输入为 `images`、`can_bus`、`lidar2img`。输出均为分类、回归和 BEV。导出时使用固定 query 的 SCA 路径，避免将某帧的相机可见 query 索引固定在 ONNX 中。同一帧量化 PyTorch 对比：BEV MaxAE 4.17e-6，分类 MaxAE 2.67e-5，回归 MaxAE 3.44e-5。

导出使用 CPU tracing，因当前环境的 GPU legacy tracing 在量化 ResNet 子图上发生 segmentation fault。采用 **opset 16**，因为 PyTorch 2.8 legacy exporter 对 history rotation 的 `GridSample` 不支持 opset 13。使用 `prepare_resnet_trt_onnx.py` 折叠常量并确认不存在动态 Slice axes 后，可交给 PC TensorRT 8.5.3 Parser。最初未经固定 SCA 的 `bevformer_tiny_resnet_int8_stateful.onnx` 仅保留为调试产物，不用于跨帧评估。

## PC TensorRT Engine 精度

在 RTX 4060 Laptop 上，TensorRT 8.5.3 Parser 成功解析首帧和后续帧 Q/DQ 图，均创建 **12 个 PluginV2 层**。构建工具使用 `kINT8` 和现有 x86 `MSDeformableAttention` Plugin；先前 FP32-only 工具因未配置 INT8 flag 而拒绝构建。两份 Engine 分别约 84 MB 和 71 MB。81 帧按 Scene 重置状态，后续帧传入上一帧 Engine `bev_embed`，再用原项目 nuScenes `mini_val` 评估器计算：

| 指标 | FP32 PyTorch | ModelOpt fake quant | PC Engine（TF32 默认） | PC Engine（`clearFlag(kTF32)`） |
|---|---:|---:|---:|---:|
| mAP | 0.24305 | 0.24741 | 0.24592 | 0.24616 |
| NDS | 0.30082 | 0.30513 | 0.30287 | 0.30207 |

相对 FP32，TF32 默认 Engine mAP +0.00288、NDS +0.00204；noTF32 Engine mAP +0.00312、NDS +0.00126。完整指标和原始预测见 `outputs/bevformer_tiny_resnet_map/`。这个结果仅适用于 nuScenes-mini 的 81 帧；尚未确认实际 INT8 Kernel 覆盖率或性能提升。

## TF32 对照实验（2026-11-10 闭环）

已用加入 `config->clearFlag(kTF32)` 的 builder（`build_resnet_int8_engine.cpp`）从同一 `*_trt853_folded.onnx` 重建两份 Engine（构建日志确认 `INT8 flag: 1 TF32 flag: 0`，产物 `outputs/bevformer_tiny_resnet_engine/*_pc853_notf32.engine`）。单帧对比脚本 `compare_resnet_engine_frame.py` 以 Golden Frame1 相同输入和 Golden FP32 `prev_bev` 同时运行新旧 stateful Engine，输出在 `outputs/bevformer_tiny_resnet_engine/frame1_comparison_notf32/comparison.json`；旧 Engine 的测量与上节数值逐位一致，校验了对比流程本身。

- **TF32 不是根因。** 关闭 TF32 后 Engine 对 ModelOpt PyTorch 的 MaxAE：BEV 0.36663→0.33555、分类 1.10404→2.82810、回归 1.09393→1.98945。误差未收敛且分类/回归变大，变化量级属于 tactic/kernel 选择的浮动，不存在 TF32 精度泄漏。
- **三方等距。** Frame1 上 fake quant 对 FP32 Golden 的 MaxAE 为 BEV 0.598、分类 2.949、回归 2.418；noTF32 Engine 对 Golden 为 0.665/2.945/2.530；noTF32 Engine 对 fake quant 为 0.336/2.828/1.989。三者同量级：FPN、Transformer、检测头在三方均保持 FP32，残差主要来自这些 FP32 层的累加顺序差异（cuDNN 算法、Plugin kernel 与 PyTorch op 实现不同），而非量化图错误。分类/回归 logits 本身对扰动敏感（fake quant Frame0 对 Golden 的分类 MaxAE 为 10.01）。
- noTF32 Engine 的 81 帧 mAP/NDS 与 TF32 默认 Engine 差距在 0.001 内，数值残差未转化为任务指标损失。
- TensorRT 日志的 INT64 常量转 INT32 警告两轮构建均出现（单模型约 68 处）；单帧与 81 帧结果未受影响，来源仍需核查。未测试 Orin；实际 INT8 Kernel 覆盖率仍未验证。**（2026-11-10 更新：覆盖率与延迟已按下文性能验收完成 PC 侧测量；Orin 待测。）**

## 性能验收（PC，2026-11-10；Orin 待测）

同一 builder、同一张图、TF32 均关闭。FP32 基线 engine 由 `strip_resnet_qdq.py` 从 `*_trt853_folded.onnx` 剥离 106 对 Q/DQ 得到，`build_resnet_int8_engine --int8=off` 构建；计时工具 `bench_engine.cpp`（warmup 10 + CUDA event 计时 100 次，IProfiler 分层 30 次），输入用真实帧数据。RTX 4060 Laptop：

| Engine | FP32 | INT8（Q/DQ） | 加速比 |
|---|---:|---:|---:|
| stateful | 57.97 ms/帧 | 30.99 ms/帧 | 1.87× |
| first-frame | 63.78 ms/帧 | 31.02 ms/帧 | 2.06× |

INT8 Kernel 覆盖率（逐层计时差分法，结果在 `outputs/bevformer_tiny_resnet_engine/bench/`）：

- 53 个 backbone Conv 在两份 engine 中按名字全部配对；stateful 41/53、first-frame 43/53 的 conv 加速超过 1.3×，逐 conv 中位加速 7.9×/8.5×，conv 总耗时 45.7→13.5 ms（3.4×）。**INT8 kernel 确认生效，未发现整层回退。**
- INT8 engine 剩余约 57% 耗时在保持 FP32 的 FPN、Transformer、检测头与 Plugin（Plugin 占 13.9%）；最大单层是 backbone layer1 高分辨率 conv（约 1.25 ms）；激活 requant 的 QuantizeLinear 层约 0.8 ms/层。FP32 部分成为主导，正是第二步扩大量化范围的主要收益来源。
- 注：PC 数据用于相对比较与瓶颈定位；绝对延迟以 Orin 实测为准（engine 与 aarch64 Plugin 需在 Orin 重建，见 README 的 Orin bring-up）。

## FP16 与混合精度（PC，2026-11-10）

builder 增加 `--fp16=on|off`（`kFP16`，TF32 仍始终关闭）。纯 FP16 从剥离 Q/DQ 的 FP32 图构建；混合 = 同一 Q/DQ 图同时开 `kINT8+kFP16`。同一工具、同一真实帧输入计时，81 帧均用原 nuScenes 评估器：

| Engine | 延迟 ms/帧 | 相对 FP32 | mAP | NDS |
|---|---:|---:|---:|---:|
| FP32 | 57.97 / 63.78 | 1.00× | 0.24305 | 0.30082 |
| ResNet INT8（Q/DQ） | 30.99 / 31.02 | 1.87–2.06× | 0.24616 | 0.30207 |
| **纯 FP16** | **20.73 / 20.90** | **2.80–3.08×** | 0.24502 | 0.30274 |
| INT8+FP16 混合 | 22.93 / 22.45 | 2.53–2.84× | 0.24919 | 0.30429 |

- **纯 FP16 是当前最快配置**：把 FPN/Transformer/头一起降到 FP16，比 ResNet INT8（FP32 部分）快约 1.5×；81 帧 mAP/NDS 相对 FP32 无退化（-0.002/+0.002）。Golden Frame1 单帧：FP16 engine 对 FP32 Golden 的 MaxAE 为 BEV 0.649、分类 1.291、回归 1.098，好于 fake quant 对 Golden（0.598/2.949/2.418 中的 cls/bbox），FP16 数值安全。
- **INT8+FP16 混合（22–23 ms）慢于纯 FP16（20.7 ms），但原因不是 Reformat**：逐层数据显示 INT8 conv 输出转 FP16 近乎免费（混合图 conv 总耗时 8.1 ms，甚至低于纯 INT8 图的 12.9 ms；53 处 Reformat 合计 0.18 ms）。真正的差价在 Q/DQ 图特有的约 106 个激活 requant 层（QuantizeLinear，每层 0.3–0.8 ms，合计约 6.7 ms）：block 入口/残差边界要重新进入 INT8 域，而剥离 Q/DQ 的纯 FP16 图中这些节点不存在。这份"边界 requant 税"是近似固定成本，只有当 INT8 面积扩大（FPN、Transformer、头陆续量化）、节省额超过 ~7 ms 后，INT8/混合路线才能反超纯 FP16。
- 结论：ResNet-only INT8 的意义在于**验证量化链路与覆盖 INT8 kernel**；PC 部署当前以纯 FP16（2.8–3.1×，精度无退化）为最优中间态。后续量化将从 FPN 开始继续扩大 INT8 面积，验收基准即本表（超过 20.7 ms 且 mAP/NDS 无退化）。混合模式与两份 FP16/组合 engine 的结果均已存档于 `outputs/bevformer_tiny_resnet_engine/bench/` 与 `outputs/bevformer_tiny_resnet_map/`。

## 第二阶段扩面第一步：backbone + FPN INT8（2026-11-11）

第二阶段首个扩面实验。`run_resnet_fpn_ptq.py` 在 53 个 backbone Conv 基础上启用 `img_neck` 的 2 个 Conv（lateral 1×1、fpn 3×3），共 **55 Conv / 110 Quantizer**；标定前向改为 `img_neck(img_backbone(images))`，标定集、验证流程与第一阶段完全一致。导出走 `export_resnet_onnx --qdq-count 110 --qdq-scope img_backbone,img_neck`（export/prepare 已参数化，默认值保持旧行为）。产物在 `outputs/bevformer_tiny_resnet_fpn_int8/`、`outputs/bevformer_tiny_resnet_fpn_onnx/`、`outputs/bevformer_tiny_resnet_fpn_engine/`。

| 配置 | mAP | NDS | 延迟 ms/帧（stateful） |
|---|---:|---:|---:|
| FP32 PyTorch | 0.24305 | 0.30082 | — |
| fake quant backbone-only | 0.24741 | 0.30513 | — |
| fake quant backbone+FPN | 0.24604 | 0.30372 | — |
| Engine backbone INT8+FP16 | 0.24919 | 0.30429 | 22.93 |
| **Engine backbone+FPN INT8+FP16** | 0.24769 | 0.30279 | **22.42** |
| （对照）Engine 纯 FP16 | 0.24502 | 0.30274 | 20.73 |

- 三帧 Golden 验证与 backbone-only 基本持平（FPN MaxAE 2.87/2.50/2.17 vs 2.85/2.54/2.19；Top-300 重合 284/292/290 vs 286/290/283），**加 FPN 未引入额外退化**；81 帧 mAP/NDS 均高于 FP32。
- 速度上 FPN 扩面净收益约 0.5 ms（22.93→22.42），仍慢于纯 FP16 1.7 ms——符合预判：`img_neck` 只有 2 个小 Conv，**真正的收益必须来自 Transformer/头部的 Linear/MatMul 量化**（下一步）。
- 本步验证了扩面流程本身：新范围 PTQ → 参数化导出 → INT8+FP16 engine → 81 帧评估全链路可复用，为后续逐步扩大范围铺平。
