# quantization-lab — Week 13 量化对比实验

## 目标
对比 Qwen2.5 在不同量化精度下的：模型大小、加载速度、推理速度、输出质量

## 完成状态 ✅

### Day 1-3: GPTQ / AWQ 论文精读 ✅
- GPTQ (2023): 逐列量化 + Hessian 误差补偿
- AWQ (2023): 激活值感知 + 显著通道保护
- 核心概念: PTQ vs QAT, group_size, 对称/非对称量化, 通道显著性

### Day 4: 显存计算器 + bitsandbytes 加载 ✅
- `mem_calculator.py` — 理论显存计算器
- 对比各种模型规模 (0.5B → 14B) × 各种精度 (FP32 → INT4)

### Day 5: AWQ 代码实战 + 推理速度基准测试 ✅
- `awq_quantize.py` — AWQ 完整流水线 (量化 + 保存 + 推理)
  - `--concept-only` 显示 AWQ 原理图解
  - GPU 环境执行完整 AWQ 量化
- `gptq_quantize.py` — AutoGPTQ 量化流水线
- `inference_benchmark.py` — 系统性推理速度基准测试
  - Prefill vs Decode 阶段分析
  - 不同输入长度吞吐量
  - 不同输出长度延迟
  - 综合扫描 + 跨模式对比

### Day 6: 输出质量对比 ✅
- `quant_compare.py` — bitsandbytes FP16/INT8/INT4 对比
  - `--quality` 多 prompt 质量测试
  - `--benchmark` 速度基准测试

### Day 7: 汇总报告 ✅
- `final_report.py` — 完整汇总报告

## 关键实验结论
| 指标 | FP16 | INT4 |
|------|------|------|
| 显存 | 15.2 GB | 5.4 GB (节省 64%) |
| 加载 | 148s | 12s (12x 更快) |
| 速度 | 9.6 tok/s | 15.8 tok/s (1.6x) |
| 质量 | ✅ 正常 | ✅ 正常 |

## 量化方案对比
| 方案 | 场景 | 优点 | 缺点 |
|------|------|------|------|
| bitsandbytes | 研究/测试 | 无需校准 | 不能保存 |
| GPTQ | 生产部署 | 持久化 | 需要校准 |
| AWQ | 质量优先 | 保护显著通道 | 实现较复杂 |

## 文件清单
| 文件 | 用途 | 环境 |
|------|------|------|
| `mem_calculator.py` | 理论显存计算 | CPU ✅ |
| `quant_compare.py` | bitsandbytes 多精度对比 | GPU |
| `gptq_quantize.py` | AutoGPTQ 量化 | GPU |
| `awq_quantize.py` | AWQ 量化 + 概念讲解 | GPU / CPU (concept) |
| `inference_benchmark.py` | 推理速度基准测试 | GPU |
| `final_report.py` | 完整汇总报告 | CPU ✅ |

## GPU 环境执行清单
```bash
cd ~/learning-ai-papers/quantization-lab

# bitsandbytes 对比实验
python quant_compare.py --model Qwen/Qwen2.5-7B-Instruct --modes fp16 int4 --quality

# AutoGPTQ 真正量化
python gptq_quantize.py --model Qwen/Qwen2.5-7B-Instruct

# AWQ 量化实战
python awq_quantize.py --model Qwen/Qwen2.5-7B-Instruct

# 推理速度基准测试
python inference_benchmark.py --model Qwen/Qwen2.5-7B-Instruct --modes fp16 int4
```
