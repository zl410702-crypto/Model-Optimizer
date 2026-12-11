# BEVFormer-tiny INT8/PTQ 方案对比与推荐

日期：2026-11-11
范围：PC RTX 4060 Laptop，ModelOpt 0.41.0，PyTorch 2.8.0+cu128，PC TensorRT 8.5.3 x86 和现有 MSDeformableAttention Plugin。

## 结论摘要

- **PC 上当前最快方案是纯 FP16**：20.728 ms/帧。已有 nuScenes-mini 指标为 mAP 0.24502、NDS 0.30274，进程显存峰值约 430 MiB。
- **当前实测 Engine 中 mAP 最高的是 ResNet INT8 + FP16**：mAP 0.24919、NDS 0.30429；1000 次 clean latency 为 22.403 ms/帧，显存峰值约 432 MiB。相对纯 FP16，mAP 高 0.00417，但慢约 1.675 ms。
- **更广 Transformer INT8 覆盖的候选是 attention projection 方案**：对 TSA/SCA/Decoder 的 24 个 `value_proj` / `output_proj` Linear 量化，Engine mAP 0.24689、NDS 0.30306，延迟 21.794 ms/帧、显存峰值约 428 MiB。相对纯 FP16，mAP 高 0.00187，延迟慢约 1.066 ms。
- 将范围扩至整个 Transformer，或再给 FFN 加权重量化，没有带来可测的延迟收益；mAP 反而下降。FFN activation INT8 的 TensorRT 路径则出现严重数值偏差，当前不可用。
- 所有检测指标来自 nuScenes-mini 的同一 81 帧、2 个 Scene。它们用于方案筛选，不代表完整 nuScenes 验证集表现，也不应直接外推到 Orin。

## 测试条件与口径

- FP32、ModelOpt fake-quant 和 TensorRT Engine 结果分开统计。**fake-quant 不是 TensorRT INT8 Kernel 执行**。
- 完整集验证使用原 BEVFormer `test_pipeline` 导出的 v1.0-mini 81 帧。各方案按 scene 顺序运行，scene 切换时重置 `prev_bev`，同一 scene 内反馈前帧 BEV。输入 manifest 和图像 SHA256 检查通过。
- PTQ 主方案使用 `max`、128 帧、8 个 Scene；标定使用 Stateful 前向和状态反馈。校准帧来自单独的校准集，验证集为这 81 帧。
- 表中 TensorRT latency 来自同一个 `bench_engine`：warmup 10 次、IProfiler 30 次、clean CUDA-event 计时 1000 次，使用相同 Frame1 输入。采样期间没有并行 Engine builder。
- 显存为 `nvidia-smi` 进程级峰值；GPU 总显存采样包含桌面进程，不用于方案间的进程显存比较。
- TensorRT 构建启用 INT8 Q/DQ、FP16（标为混合方案）、关闭 TF32，加载 12 个现有 MSDeformableAttention Plugin 层。性能是 RTX 4060 PC 数据，不是 Orin 数据。

## TensorRT Engine 端到端结果

| 方案 | INT8 覆盖范围 | 启用 Quantizer | Calibration | mAP | NDS | Stateful clean latency | 进程显存峰值 | 判断 |
|---|---|---:|---|---:|---:|---:|---:|---|
| FP32 Golden 指标 | 无 | 0 | — | 0.24305 | 0.30082 | — | — | 精度参照 |
| 纯 FP16 | 全图 FP16 | — | — | 0.24502 | 0.30274 | **20.728 ms** | 430 MiB | 当前最快 |
| ResNet INT8 + FP16 | Backbone 53 个 Conv；FPN/Transformer 保持浮点 | 106 | max / 128 | **0.24919** | **0.30429** | 22.403 ms | 432 MiB | 当前 Engine mAP 最高；比 FP16 慢 1.675 ms |
| ResNet + FPN INT8 + FP16 | Backbone 53 个 + FPN 2 个 Conv | 110 | max / 128 | 0.24769 | 0.30279 | 22.386 ms | 430 MiB | 延迟与 ResNet-only 相当，精度更低；扩 FPN 暂无优势 |
| Attention projection INT8 + FP16 | 上述 Conv + 24 个 `value_proj` / `output_proj` Linear | 158 | max / 128 | 0.24689 | 0.30306 | 21.794 ms | 428 MiB | 较广 INT8 覆盖候选；速度接近其他混合方案 |
| Full Transformer INT8 + FP16 | 上述 Conv + 27 个 Transformer Linear | 164 | max / 128 | 0.24112 | 0.30367 | 21.811 ms | 426 MiB | 比 attention projection 延迟相同，mAP 低 0.00577 |
| Full Transformer + FFN weight-only | Full Transformer 范围，FFN Linear 权重 INT8、activation 保持浮点 | 182 | max / 128 | 0.24056 | 0.30299 | 21.788 ms | 首帧 420 MiB；Stateful 未采集 | 对比 attention projection 没有可测速度优势，mAP 低 0.00634 |
| FFN activation + weight INT8 诊断图 | ResNet/FPN + FFN activation/weight INT8 | 146 | max / 128 | 0.00919* | 0.03081* | 未作为候选测定 | — | TensorRT 与 fake-quant 严重失配；不可用 |

`*` FFN activation 结果保留为失败诊断，不代表可接受的量化方案。相同配置经重新构建后仍复现大误差；另一个 full-transformer activation Engine 的 mAP/NDS 也只有 0.01142/0.02215。

相对 FP16，当前主要 INT8 混合方案的 latency 均未变快：ResNet-only 慢 8.1%，FPN 方案慢 8.0%，Attention projection 慢 5.1%，Full Transformer 慢 5.2%。量化确实缩小了 Engine 或增加了 INT8 运算范围，但目前尚未换来整网加速。

### TensorRT latency 与显存证据

| 方案 | JSON / CSV |
|---|---|
| FP16 | `outputs/bevformer_tiny_attention_proj_engine/bench/fp16_clean_1000.json`、`fp16_memory_clean.csv` |
| ResNet INT8 + FP16 | `outputs/bevformer_tiny_resnet_engine/bench/int8fp16_stateful_clean_1000.json`、`int8fp16_stateful_memory_1000.csv` |
| ResNet + FPN INT8 + FP16 | `outputs/bevformer_tiny_resnet_fpn_engine/bench/fpn_int8fp16_stateful_clean_1000.json`、`fpn_int8fp16_stateful_memory_1000.csv` |
| Attention projection INT8 + FP16 | `outputs/bevformer_tiny_attention_proj_engine/bench/stateful_clean_1000.json`、`stateful_memory_clean.csv` |
| Full Transformer INT8 + FP16 | `outputs/bevformer_tiny_attention_proj_engine/bench/final_int8_fp16_clean_1000.json`、`final_int8_fp16_memory_clean.csv` |
| Full Transformer + FFN weight-only | `outputs/bevformer_tiny_transformer_final_ffn_wo_engine/bench/stateful_frame1_1000.json` |
| FFN weight-only 首帧 Engine | `outputs/bevformer_tiny_transformer_final_ffn_wo_engine/bench/first_frame_final_ffn_wo_memory_1000.json`、`first_frame_final_ffn_wo_memory.csv` |

## Calibration 方法与样本数

以下是同一 full-transformer fake-quant 配置的 81 帧结果；这些值不是 TensorRT Engine 结果。

| 算法 | Calibration 帧数 | mAP | NDS | 相对 FP32 mAP / NDS |
|---|---:|---:|---:|---:|
| max | 32 | 0.23708 | 0.29628 | -0.00597 / -0.00454 |
| max | 64 | 0.23927 | 0.29614 | -0.00378 / -0.00468 |
| max | 128 | **0.24149** | **0.30353** | -0.00155 / +0.00270 |
| MSE | 32 | 0.23726 | 0.29609 | -0.00579 / -0.00473 |
| MSE | 128 | 0.23540 | 0.29598 | -0.00764 / -0.00485 |

在这些已测条件下，增加校准数据从 32/64 帧到 128 帧改善 full-transformer 的检测指标；MSE 标定虽降低部分 Tensor 误差，但 mAP/NDS 没有改善。建议后续主线保留 `max / 128`，不以单 Tensor 误差替代任务指标。

其他 128 帧 fake-quant 对照：FP32 0.24305/0.30082；ResNet-only 0.24741/0.30513；ResNet+FPN 0.24604/0.30372；Attention projection 0.24478/0.30327；Full Transformer 0.24149/0.30353；FFN activation+weight 0.24574/0.30275（均为 mAP/NDS）。量化方案排序不能只看 fake-quant，最终要以相应 Engine 的 81 帧评估为准。

配置与结果 JSON：

- `outputs/bevformer_tiny_transformer_final_max32_int8/report.json`
- `outputs/bevformer_tiny_transformer_final_max64_int8/report.json`
- `outputs/bevformer_tiny_transformer_final_int8/report.json`
- `outputs/bevformer_tiny_transformer_final_mse32_int8/report.json`
- `outputs/bevformer_tiny_transformer_final_mse128_int8/report.json`

## 误差诊断

### 有效方案的 Engine-to-fake-quant 单帧差异

Frame1 使用同一 Golden 输入和 Golden `prev_bev`。下表给出 Engine 输出相对各自 ModelOpt PyTorch fake-quant 输出的 MAE，张量顺序为 BEV / classification / regression：

| 方案 | Engine vs fake-quant MAE | Engine vs FP32 Golden MAE |
|---|---|---|
| Attention projection INT8 | 0.05317 / 0.05361 / 0.03553 | 0.06161 / 0.06631 / 0.04719 |
| FFN weight-only | 0.05297 / 0.05321 / 0.03518 | 0.06367 / 0.09159 / 0.08246 |

FFN weight-only 的 Engine 输出和自己的 fake-quant 对得较好，但其 81 帧 mAP 低于 Attention projection；增加这些权重量化器没有形成可见的吞吐收益。

### FFN activation INT8 的 TensorRT 偏差

- 重新构建的 FFN activation+weight INT8 Engine 在 Frame1 相对相同 ModelOpt fake-quant 输出，BEV / cls / bbox 的 MAE 分别约为 **0.619 / 0.978 / 0.714**。
- FFN weight-only Engine 在对应诊断配置下相同指标约为 **0.0378 / 0.0477 / 0.0301**。
- 完整 FFN activation Engine 的 mAP 从 fake-quant 的 0.24574 降至约 0.00919。重新构建后仍出现大误差，因此不是旧 Engine 文件或单次构建偶发问题。
- 当前证据把问题范围收敛到 TensorRT 8.5.3 对 FFN activation Q/DQ / MatMul 子图的执行路径；具体第一个错误节点尚未用逐节点 TensorRT 输出钩子定位。构建日志中的 FP16 subnormal 权重和 INT64 转 INT32 警告目前不能单独解释误差。

在定位该子图前，不应使用 FFN activation INT8 Engine，也不应把其低 mAP 当成普通量化精度损失。

## 推荐方案

| 使用目标 | 推荐 | 原因 |
|---|---|---|
| PC 端当前最低延迟 | **纯 FP16** | 20.728 ms/帧，是已测方案中最快；指标与 FP32 Golden 接近且没有明显退化 |
| 需要 INT8 且优先 mAP | **ResNet INT8 + FP16** | 81 帧 Engine mAP/NDS 最高，但比 FP16 慢 1.675 ms；上线前应在更大验证集确认指标收益 |
| 需要把 INT8 扩到 Transformer，同时控制精度风险 | **Attention projection INT8 + FP16** | 只扩展 `value_proj` / `output_proj`，Engine 81 帧指标略高于 FP32，延迟比纯 FP16多约 1.066 ms；目前未获得整网加速 |
| 不建议 | Full Transformer activation INT8、FFN activation INT8；也暂不建议给 FFN 加 weight-only | 前者出现 TensorRT 严重偏差；后者延迟与 Attention projection 相同量级、mAP更低 |

因此目前不存在一个同时胜过 FP16 的速度、ResNet INT8+FP16 的 mAP、以及 Attention projection 方案的 Transformer INT8 覆盖范围的单一配置。若“平衡”主要指部署速度，选 FP16；若必须交付 INT8，则按目标在 ResNet INT8+FP16（偏精度）和 Attention projection（偏扩面）之间选择。

## 限制与下一步

1. 81 帧、2 个 Scene 的 mini_val 规模有限，量化后指标小幅上升不能视为真实模型精度提升。推荐方案需在更大验证集和目标场景复测。
2. PC TRT 8.5.3 x86 与 Orin 的 TensorRT / Plugin / GPU 不同；本文延迟、显存和 FFN Q/DQ 结论均不能直接代替 Orin 实测。
3. 对 FFN activation Engine 继续做节点级 TensorRT 中间值对比，定位首个发生偏差的 QuantizeLinear / MatMul 边界；在定位前保持 activation 浮点。
4. 如果目标是实际 INT8 加速，下一轮应使用 TensorRT layer profiler 对 Attention projection 的 Linear/MatMul 做逐层配对，核验 INT8 kernel 覆盖，并优先减少 Q/DQ 边界成本；当前整网结果显示扩面还没有超过 FP16。

## 主要结果文件

- 81 帧基线与 ResNet/FPN/Transformer Engine 指标：`outputs/bevformer_tiny_resnet_map/metrics_comparison.json`
- Attention projection Engine 指标：`outputs/bevformer_tiny_attention_proj_map/metrics_comparison.json`
- 本轮 FFN weight-only Engine 指标、完整预测和 provenance：`outputs/bevformer_tiny_final_ffnwo_map/`
- FFN full activation fake-quant 与 Engine 诊断：`outputs/bevformer_tiny_ffn_map/metrics_comparison.json`、`outputs/bevformer_tiny_transformer_diag_ffn/`
- Calibration count/method 对照：`outputs/bevformer_tiny_calib_*_map/metrics_comparison.json`
- ResNet/FPN Engine 性能与 INT8 Kernel 分析：`examples/bevformer_tiny/RESNET_INT8_PTQ_REPORT.md` 和各方案 `outputs/*/bench/`
