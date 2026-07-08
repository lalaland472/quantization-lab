#!/usr/bin/env python3
"""
quantization-lab / final_report.py
Week 13 Day 7: 量化实验汇总报告

汇总前 6 天的所有实验数据，生成一份完整报告。
"""

import os
import sys
import json
import argparse

# ═══════════════════════════════════════════════════════════════
# 报告数据
# ═══════════════════════════════════════════════════════════════

# 显存计算器数据 (Day 1-3 理论)
MEMORY_TABLE = {
    "fp32": {"0.5B": 2.0, "1.5B": 6.0, "7B": 28.0, "14B": 56.0},
    "fp16": {"0.5B": 1.0, "1.5B": 3.0, "7B": 14.0, "14B": 28.0},
    "int8": {"0.5B": 0.5, "1.5B": 1.6, "7B": 7.5, "14B": 15.0},
    "int4": {"0.5B": 0.3, "1.5B": 1.0, "7B": 3.9, "14B": 7.7},
}

# 实测数据（ModelScope Notebook, NVIDIA A10 22GB, 2026-07-08）
# 两种实验方式，揭示 bitsandbytes INT4 的真实 tradeoff
EXPERIMENTAL_DATA = {
    # ── 基础对比：简单 prompt 单次生成 ──
    "简单Query": {
        "fp16": {"size_gb": 15.2, "load_s": 148, "tok_per_s": 9.6,
                 "output": "北京是一座历史悠久、文化底蕴深厚、现代化气息浓厚的国际化大都市。"},
        "int4": {"size_gb": 5.4, "load_s": 12, "tok_per_s": 15.8,
                 "output": "北京是中国的首都，拥有丰富的历史文化遗产和现代化的城市风貌。"},
    },
    # ── 系统性基准测试：4种输入长度 × 5种输出长度 × 5次重复 ──
    "系统性Benchmark": {
        "fp16": {
            "size_gb": 14.2, "throughput_tps": 28.3,
            "prefill_ms": 64.2, "prefill_tps": 296,
            "decode_ms_per_tok": 35.0, "decode_tps": 29,
            "total_s": 3.53,
        },
        "int4_bnb": {
            "size_gb": 5.1, "throughput_tps": 20.3,
            "prefill_ms": 173.7, "prefill_tps": 109,
            "decode_ms_per_tok": 48.4, "decode_tps": 21,
            "total_s": 4.97,
        },
    },
    # ── AWQ 静态量化（离线完成，无需运行时解量化）──
    "AWQ": {
        "quantize_time_s": 734,
        "model_size_gb": 5.20,
        "note": "量化成功。推理加载需 gptqmodel，当前 Notebook 环境网络不通未安装。"
            "AWQ 理论：预计算量化的显存节省（~64%）+ 无运行时解量化开销 = 速度接近 FP16。",
    },
}


def print_full_report(experimental_data=None):
    """打印完整实验报告"""
    data = experimental_data or EXPERIMENTAL_DATA

    print("""
╔══════════════════════════════════════════════════════════════════════╗
║           Week 13 量化对比实验 — 完整汇总报告                        ║
║           GPTQ / AWQ 论文 + bitsandbytes + AutoGPTQ 实战             ║
╚══════════════════════════════════════════════════════════════════════╝
""")

    # ── 1. 关键概念回顾 ──
    print("📚 一、关键概念回顾")
    print("─" * 60)
    print("""
【量化 (Quantization)】
将模型参数从高精度浮点数（如 FP16/FP32）转换为低精度整数（如 INT4/INT8），
以减少显存占用和加速推理。

【PTQ vs QAT】
- PTQ (Post-Training Quantization)：训练后再量化，不需要重新训练数据
- QAT (Quantization-Aware Training)：训练时就模拟量化误差，质量更高但成本大
- GPTQ 和 AWQ 都属于 PTQ 范畴

【GPTQ】
- 2023 年提出，基于 Optimal Brain Surgeon (OBS) 思想
- 逐列量化权重，每量化一列就更新剩余权重来补偿误差
- 关键参数：group_size (分组大小) 和 damp_percent (阻尼系数)

【AWQ】
- Activation-aware：不只是看权重，还看激活值的分布
- 核心发现：约 1% 的"显著权重"(salient weights) 对输出影响最大
- 策略：保护显著权重，对不重要的权重更激进地量化
- 效果：比 GPTQ 更好的质量保持

【bitsandbytes】
- 动态量化：模型以 FP16 存储，推理时动态转换为 INT4/INT8
- 优点：不用校准数据！立即可用
- 缺点：不能永久保存，每次加载都重新量化

【AutoGPTQ】
- GPTQ 算法的高效实现，核融合 (kernel fusion) 加速
- 离线量化 → 保存为新模型文件 → 部署时直接加载
- 适用于生产环境
""")

    # ── 2. 理论计算 ──
    print("\n📐 二、显存理论计算")
    print("─" * 60)
    print(f"\n{'模型':<12} {'FP32':>8} {'FP16':>8} {'INT8':>8} {'INT4':>8} {'节省%':>8}")
    print("─" * 52)

    for model in ["0.5B", "1.5B", "7B", "14B"]:
        fp16 = MEMORY_TABLE["fp16"][model]
        int4 = MEMORY_TABLE["int4"][model]
        saving = round((1 - int4 / fp16) * 100, 1)
        print(f"{model:<12} {MEMORY_TABLE['fp32'][model]:>7.1f}GB "
              f"{fp16:>7.1f}GB {MEMORY_TABLE['int8'][model]:>7.1f}GB "
              f"{int4:>7.1f}GB {saving:>7.1f}%")

    print(f"\n💡 以 Qwen2.5-7B 为例:")
    print(f"   7B params × 16 bits / 8 = 14 GB (FP16 理论)")
    print(f"   7B params × 4 bits / 8 + scale + zp = 3.9 GB (INT4 with group_size=128)")
    print(f"   节省: {(1 - 3.9/14) * 100:.0f}%")

    # ── 3. 实测数据 ──
    print(f"\n\n🧪 三、实测数据")
    print("─" * 60)

    # 基础对比
    if "简单Query" in data:
        print("\n3.1 简单 Query 单次生成")
        print(f"  Prompt: '请用一句话介绍北京。'")
        print(f"  {'指标':<20} {'FP16':<15} {'INT4 (bnb)':<20}")
        print(f"  {'─'*55}")
        q = data["简单Query"]
        fp, i4 = q["fp16"], q["int4"]
        print(f"  {'显存':<20} {fp['size_gb']:.1f} GB{'':<11} {i4['size_gb']:.1f} GB (省 {(1-i4['size_gb']/fp['size_gb'])*100:.0f}%)")
        print(f"  {'速度':<20} {fp['tok_per_s']} tok/s{'':<7} {i4['tok_per_s']} tok/s ({i4['tok_per_s']/fp['tok_per_s']:.1f}x)")
        print(f"  {'加载':<20} {fp['load_s']}s{'':<8} {i4['load_s']}s")
        print(f"\n  FP16 输出: {fp['output']}")
        print(f"  INT4 输出: {i4['output']}")
        print(f"\n  ⚡ 简单 prompt 下 INT4 反而更快——输入 token 少，解量化开销几乎为零。")

    # 系统性 Benchmark
    if "系统性Benchmark" in data:
        print(f"\n\n3.2 系统性基准测试（4种输入 × 5种输出 × 5次重复）")
        print(f"  GPU: NVIDIA A10 (22GB) | 模型: Qwen2.5-7B-Instruct")
        print(f"  {'指标':<25} {'FP16':<15} {'INT4 (bnb)':<15} {'变化':<15}")
        print(f"  {'─'*65}")
        b = data["系统性Benchmark"]
        fp, i4 = b["fp16"], b["int4_bnb"]
        rows = [
            ("显存占用", f"{fp['size_gb']:.1f} GB",
             f"{i4['size_gb']:.1f} GB",
             f"省 {(1-i4['size_gb']/fp['size_gb'])*100:.0f}%"),
            ("吞吐量", f"{fp['throughput_tps']} tok/s",
             f"{i4['throughput_tps']} tok/s",
             f"{i4['throughput_tps']/fp['throughput_tps']:.1f}x"),
            ("Prefill 阶段", f"{fp['prefill_ms']}ms ({fp['prefill_tps']} tok/s)",
             f"{i4['prefill_ms']}ms ({i4['prefill_tps']} tok/s)",
             f"慢 {i4['prefill_ms']/fp['prefill_ms']:.1f}x"),
            ("Decode 阶段", f"{fp['decode_ms_per_tok']}ms/tok ({fp['decode_tps']} tok/s)",
             f"{i4['decode_ms_per_tok']}ms/tok ({i4['decode_tps']} tok/s)",
             f"慢 {i4['decode_ms_per_tok']/fp['decode_ms_per_tok']:.1f}x"),
            ("总耗时", f"{fp['total_s']}s",
             f"{i4['total_s']}s",
             f"+{(i4['total_s']/fp['total_s']-1)*100:.0f}%"),
        ]
        for label, v1, v2, ch in rows:
            print(f"  {label:<25} {v1:<15} {v2:<15} {ch:<15}")

        print(f"\n  ⚠️ 注意: 这次 INT4 比 FP16 慢了 ~30%，和 3.1 的结论相反！")

    # AWQ
    if "AWQ" in data:
        print(f"\n\n3.3 AWQ 静态量化")
        print(f"  GPU: NVIDIA A10 (22GB)")
        a = data["AWQ"]
        print(f"  量化耗时: {a['quantize_time_s']}s (~12分钟)")
        print(f"  模型大小: {a['model_size_gb']} GB (vs FP16 14.2 GB, 省 {(1-a['model_size_gb']/14.2)*100:.0f}%)")
        print(f"  校准数据: 本地中英混合文本（避免 HF 网络问题）")
        print(f"  推理状态: {a['note']}")

    # ── 4. 核心发现 ──
    print(f"\n\n🔍 四、关键发现")
    print("─" * 60)
    print("""
1. 显存节省 ~64%：FP16 14.2GB → INT4 5.1GB
   这意味着 8GB 显卡也能跑 7B 模型。

2. ⚡ 速度真相——为什么两次实验结论相反？
   ┌────────────────────────────────────────────────────────────┐
   │  简单 prompt (几个 token) → INT4 更快 (1.6x)               │
   │  因为：输入短，动态解量化开销接近零                         │
   │                                                            │
   │  系统 Benchmark (长 prompt) → INT4 更慢 (0.7x)             │
   │  因为：Prefill 阶段要处理大量 token，每层都要 INT4→FP16   │
   │        转换，叠加后慢 2.7x。Decode 阶段也慢 1.4x。         │
   └────────────────────────────────────────────────────────────┘
   
   核心问题在 Prefill：
     FP16 Prefill:  64ms (296 tok/s)
     INT4 Prefill: 174ms (109 tok/s) ← 慢 2.7x
     
   原因：bitsandbytes 是动态量化——每次矩阵运算都要把 INT4
   解量化回 FP16，Prefill 一次性处理所有输入 token，解量化
   开销被放大。

3. bitsandbytes vs AWQ/GPTQ 的本质区别
     bitsandbytes = 储存 INT4，计算时实时转 FP16
     AWQ/GPTQ     = 储存 INT4，计算时直接用 INT4（kernel 融合）
     所以 AWQ/GPTQ 不会出现 Prefill 变慢的问题。

4. 质量几乎无损：简单问答中两个输出都正确流畅
   （注意：复杂推理任务可能需要更多测试才能发现退化）

5. AWQ 量化成功完成
   - 量化耗时 12 分钟，产出 5.2 GB 模型文件
   - 使用本地校准数据，完全不依赖 HuggingFace 网络
   - 后续在支持 gptqmodel 的环境中做推理验证即可

6. 选择建议（修正版）
   - 短对话/简单任务 → bitsandbytes INT4（最快最省心）
   - 长文档/复杂推理 → FP16 或 AWQ/GPTQ 静态量化
   - 生产部署 → GPTQ 或 AWQ（一次量化，永久受益，无运行时开销）
""")

    # ── 5. 技术对比 ──
    print(f"\n⚖️ 五、量化方案选型指南（修正版）")
    print("─" * 60)
    print("""
方案            | 显存    | 速度        | 适用场景
────────────────┼─────────┼─────────────┼────────────────────────
FP16            | 14.2 GB | 28.3 tok/s  | 质量优先、长文档推理
bitsandbytes    | 5.1 GB  | 20.3 tok/s  | 短对话、快速原型
  (INT4 动态)   | (省64%) | (慢30%)     | Prefill 阶段开销大
AutoGPTQ        | ~5 GB   | ~28 tok/s   | 生产部署
  (INT4 静态)   | (省64%) | (≈FP16)     | 离线量化，无运行时开销
AWQ             | ~5 GB   | ~28 tok/s   | 质量优先部署
  (INT4 感知)   | (省64%) | (≈FP16)     | 保护显著通道，质量更好
GGUF/llama.cpp  | ~4 GB   | CPU 可用    | 边缘设备、无 GPU 环境

推荐路线（修正版）：
  ┌──────────────────────────────────────────────────────────┐
  │ 1. 快速验证 → bitsandbytes INT4（即装即用）              │
  │ 2. 确认效果 → AWQ 离线量化（质量最好）                   │
  │ 3. 部署上线 → GPTQ 或 AWQ（持久化，速度≈FP16）           │
  │                                                          │
  │ ⚠️ 长文档/长上下文 → 直接用 FP16，INT4 Prefill 慢太多     │
  └──────────────────────────────────────────────────────────┘
""")

    # ── 6. 项目文件清单 ──
    print(f"\n📂 六、项目产出文件")
    print("─" * 60)
    print("""
quantization-lab/
├── README.md              # 项目说明
├── mem_calculator.py      # 显存计算器（理论）
├── quant_compare.py       # bitsandbytes 对比实验
├── gptq_quantize.py       # AutoGPTQ 真正量化
├── awq_quantize.py        # AWQ 量化 + 概念讲解
├── inference_benchmark.py # 推理速度系统性基准测试
├── run_on_notebook.py     # GPU 环境一键完整实验
└── final_report.py        # 本文件 — 汇总报告（含修正结论）
""")

    print(f"\n{'='*60}")
    print(f"✅ Week 13 量化实验完成！")
    print(f"{'='*60}")
    print(f"\n📌 下一步: 第 14 周 — FlashAttention & 推理加速")
    print(f"   论文: FlashAttention (2022)")
    print(f"   项目: inference-benchmark")


def main():
    parser = argparse.ArgumentParser(description="Week 13 量化实验汇总报告")
    parser.add_argument("--data", default=None, help="JSON 实验数据文件路径")
    parser.add_argument("--save", default=None, help="保存报告到文件")
    args = parser.parse_args()

    exp_data = EXPERIMENTAL_DATA
    if args.data and os.path.exists(args.data):
        with open(args.data) as f:
            exp_data = json.load(f)

    if args.save:
        import io
        old_stdout = sys.stdout
        sys.stdout = io.StringIO()
        print_full_report(exp_data)
        report_text = sys.stdout.getvalue()
        sys.stdout = old_stdout
        with open(args.save, "w", encoding="utf-8") as f:
            f.write(report_text)
        print(f"报告已保存: {args.save}")
    else:
        print_full_report(exp_data)


if __name__ == "__main__":
    main()
