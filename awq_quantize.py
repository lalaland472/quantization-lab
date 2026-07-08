#!/usr/bin/env python3
"""
quantization-lab / awq_quantize.py
Week 13 Day 5: AWQ 代码实战

AWQ vs GPTQ 的核心区别:
  - GPTQ: 只看权重，逐列量化+误差补偿
  - AWQ: 同时看权重和激活值，保护"显著通道" (salient channels)

运行方式:
    # 完整 AWQ 量化流程 (GPU 环境)
    python awq_quantize.py --model Qwen/Qwen2.5-0.5B-Instruct

    # 在 ModelScope Notebook 上跑 7B
    python awq_quantize.py --model Qwen/Qwen2.5-7B-Instruct

    # 仅对比原理（无 GPU 也能看）
    python awq_quantize.py --concept-only
"""

import os
import sys
import time
import argparse
import json
import warnings
warnings.filterwarnings("ignore")

import torch

# ═══════════════════════════════════════════════════════════════
# Part 1: AWQ 原理讲解（无 GPU 也能看）
# ═══════════════════════════════════════════════════════════════

def print_awq_concept():
    print("""
╔══════════════════════════════════════════════════════════════════════╗
║                    AWQ 论文核心概念图解                              ║
║   "Activation-aware Weight Quantization for LLMs" (2023)            ║
╚══════════════════════════════════════════════════════════════════════╝

【一句话总结】
  AWQ = GPTQ + "看激活值"。不只是均匀地量化所有权重，
  而是找出对输出影响最大的 ~1% 权重，给它们"保护"。

【核心发现：权重不是平等的】
  想象一个 Transformer 层的权重矩阵 W [d_in × d_out]。
  如果某一列的激活值特别大（比如 100x 平均值），
  那这一列哪怕量化误差很小，最终影响也会被放大 100x。

  → 这些"显著列" (salient channels) 就是 AWQ 要保护的对象。

【AWQ 的工作流程】
  ┌─────────────────────────────────────────────────────┐
  │ 1. 跑一批校准数据，记录每一层的激活值分布           │
  │ 2. 对每个权重矩阵的每一列：                          │
  │    - 计算"显著性" = max(|activation|) × max(|weight|) │
  │    - 找出 top-1% 显著列（默认 α=0.5 通道）           │
  │ 3. 对显著列：乘以一个 scaling factor > 1              │
  │    → 权重变大（量化相对误差变小）                     │
  │ 4. 对所有列执行均匀 INT4 量化                        │
  │ 5. 在下一层输入时把 scaling factor 除回去             │
  │    → 保持数学等价，但显著列的精度提高了               │
  └─────────────────────────────────────────────────────┘

【GPTQ vs AWQ 对比】
            GPTQ                  AWQ
  ─────────────────────────────────────────────────
  依据      仅权重大小            权重 + 激活值
  策略      逐列量化+误差补偿     保护显著通道+缩放
  复杂度    O(d³) or O(d²)       O(d) ← 更快！
  质量      好                    更好（尤其复杂推理）
  速度      中等                  更快量化

【类比：图书馆的书】
  GPTQ = 把每本书都尽力精简成摘要，信息丢失尽量补偿
  AWQ  = 先找出"被借最多的 1% 热门书"，这些书保持完整，
          其他 99% 的书可以大幅精简。
          结果：读者体验几乎不变，但书架空间省了 75%。

【关键公式（不要求完全理解，感受思想）】
  通道显著性 s_j = ||W_j||₂ × ||X_j||₂
  (权重列 j 的 L2 范数 × 激活值列 j 的 L2 范数)

  如果 s_j 很大 → 这一列"显著" → 保护它，用更细粒度的量化。

【为什么 AWQ 比 GPTQ 更快？】
  GPTQ 需要 O(d²) 的 Hessian 矩阵更新，AWQ 只需要 O(d) 的
  通道显著性计算。对于 7B 模型，量化时间从 ~30 分钟降到了 ~10 分钟。

【GPU 运行指令（在 ModelScope Notebook 上）】
  python awq_quantize.py --model Qwen/Qwen2.5-7B-Instruct
""")


# ═══════════════════════════════════════════════════════════════
# Part 2: AWQ 量化核心函数（GPU 环境运行）
# ═══════════════════════════════════════════════════════════════

def awq_quantize_pipeline(model_id, save_dir, bits=4, group_size=128):
    """
    AWQ 完整量化流水线:
      下载模型 → 校准 → AWQ 量化 → 保存 → 验证推理
    """
    from awq import AutoAWQForCausalLM
    from modelscope import AutoTokenizer
    from modelscope import snapshot_download

    print(f"\n{'='*60}")
    print(f"🔧 AWQ 量化流水线 — {model_id}")
    print(f"{'='*60}")

    # Step 1: 下载模型
    print("\n1️⃣  下载基座模型...")
    t0 = time.time()
    base_path = snapshot_download(model_id)
    print(f"   💾 缓存路径: {base_path}")
    print(f"   ⏱️  下载耗时: {time.time() - t0:.1f}s")

    # Step 2: 加载模型
    print("\n2️⃣  加载模型 (FP16)...")
    t0 = time.time()
    model = AutoAWQForCausalLM.from_pretrained(
        base_path,
        trust_remote_code=True,
        safetensors=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        base_path,
        trust_remote_code=True,
    )
    load_time = time.time() - t0
    print(f"   ⏱️  加载耗时: {load_time:.1f}s")

    # Step 3: AWQ 量化
    print(f"\n3️⃣  执行 AWQ 量化 (bits={bits}, group_size={group_size})...")
    print("   这一步会:")
    print("   - 跑校准数据，记录激活值分布")
    print("   - 计算每层的通道显著性")
    print("   - 对显著通道加保护性缩放")
    print("   - 执行 INT4 量化")

    t0 = time.time()

    # 量化参数
    quant_config = {
        "zero_point": True,
        "q_group_size": group_size,
        "w_bit": bits,
        "version": "GEMM",  # GEMM 比 GEMV 在大 batch 时更快
    }

    model.quantize(
        tokenizer,
        quant_config=quant_config,
        calib_data="pileval",  # AWQ 内置的校准数据集
    )

    quant_time = time.time() - t0
    print(f"   ⏱️  量化耗时: {quant_time:.1f}s")

    # Step 4: 保存
    print(f"\n4️⃣  保存 AWQ 量化模型到 {save_dir}...")
    os.makedirs(save_dir, exist_ok=True)
    model.save_quantized(save_dir)
    tokenizer.save_pretrained(save_dir)

    # 计算文件大小
    total_size = 0
    for dirpath, _, filenames in os.walk(save_dir):
        for f in filenames:
            total_size += os.path.getsize(os.path.join(dirpath, f))
    gb = total_size / (1024**3)

    print(f"   文件大小: {gb:.2f} GB")

    # Step 5: 验证推理
    print(f"\n5️⃣  验证推理...")
    prompts = [
        "请用一句话介绍北京。",
        "解释什么是机器学习。",
    ]

    for prompt in prompts:
        tokens = tokenizer(prompt, return_tensors="pt")
        if torch.cuda.is_available():
            tokens = {k: v.cuda() for k, v in tokens.items()}

        t0 = time.perf_counter()
        with torch.no_grad():
            output = model.generate(
                **tokens,
                max_new_tokens=50,
                do_sample=True,
                temperature=0.7,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        text = tokenizer.decode(output[0], skip_special_tokens=True)
        n_tokens = output.shape[1] - tokens["input_ids"].shape[1]
        tps = n_tokens / elapsed if elapsed > 0 else 0

        print(f"   📝 {prompt[:30]}...")
        print(f"   📤 {text[:100]}...")
        print(f"   ⚡ {tps:.1f} tok/s")

    return {
        "model": model_id,
        "save_dir": save_dir,
        "bits": bits,
        "group_size": group_size,
        "file_size_gb": round(gb, 2),
        "load_time_s": round(load_time, 1),
        "quant_time_s": round(quant_time, 1),
    }


# ═══════════════════════════════════════════════════════════════
# Part 3: 推理速度基准测试（通用工具）
# ═══════════════════════════════════════════════════════════════

BENCHMARK_PROMPTS = {
    "short": "1+1=?",
    "medium": "请用三句话介绍机器学习。",
    "long": "请详细解释什么是深度学习，包括它与传统机器学习的区别、主要应用领域、"
            "以及为什么近年来它变得如此流行。",
}

# 不同 token 长度用于测试（输入长度对吞吐量的影响）
TOKEN_BUDGETS = [1, 10, 50, 100, 200]


def run_benchmark(model, tokenizer, warmup=2, runs=5):
    """
    系统性推理速度基准测试。

    测试维度:
    - 不同输入长度 (短/中/长 prompt)
    - 不同输出长度 (1/10/50/100/200 tokens)
    - 预热 + 多次运行取平均
    """
    print(f"\n{'='*60}")
    print("⚡ 推理速度基准测试 (Benchmark)")
    print(f"{'='*60}")
    print(f"  Warmup: {warmup} runs | 正式测试: {runs} runs")
    print()

    results = []

    for prompt_name, prompt in BENCHMARK_PROMPTS.items():
        print(f"\n  📝 Prompt: {prompt_name} ({len(prompt)} chars)")

        inputs = tokenizer(prompt, return_tensors="pt")
        if torch.cuda.is_available():
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
        input_len = inputs["input_ids"].shape[1]

        for budget in TOKEN_BUDGETS:
            key = f"{prompt_name}_{budget}"

            # Warmup
            for _ in range(warmup):
                with torch.no_grad():
                    _ = model.generate(
                        **inputs,
                        max_new_tokens=budget,
                        do_sample=False,
                        pad_token_id=tokenizer.eos_token_id,
                    )

            # 正式测试
            times = []
            tokens_generated = []
            for i in range(runs):
                t0 = time.perf_counter()
                with torch.no_grad():
                    output = model.generate(
                        **inputs,
                        max_new_tokens=budget,
                        do_sample=False,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                elapsed = time.perf_counter() - t0
                times.append(elapsed)
                n_gen = output.shape[1] - input_len
                tokens_generated.append(n_gen)

            avg_time = sum(times) / len(times)
            avg_tokens = sum(tokens_generated) / len(tokens_generated)
            tps = avg_tokens / avg_time if avg_time > 0 else 0

            results.append({
                "prompt": prompt_name,
                "output_budget": budget,
                "input_tokens": input_len,
                "avg_time_s": round(avg_time, 3),
                "avg_tokens": round(avg_tokens, 0),
                "tok_per_s": round(tps, 1),
                "min_s": round(min(times), 3),
                "max_s": round(max(times), 3),
            })

            print(f"    max_new={budget:>3} | avg {avg_time:.3f}s | "
                  f"{tps:>6.1f} tok/s | range [{min(times):.3f}, {max(times):.3f}]")

    return results


def print_benchmark_table(results):
    """格式化打印基准测试结果"""
    if not results:
        return

    print(f"\n\n📊 基准测试汇总表")
    print("─" * 60)
    header = f"{'Prompt':<12} {'Max New':<10} {'Avg Time':<12} {'Tok/s':<10} {'Min':<10} {'Max':<10}"
    print(header)
    print("─" * len(header))

    for r in results:
        print(f"{r['prompt']:<12} {r['output_budget']:<10} "
              f"{r['avg_time_s']:<12.3f} {r['tok_per_s']:<10.1f} "
              f"{r['min_s']:<10.3f} {r['max_s']:<10.3f}")


def compare_cross_mode(benchmarks: dict):
    """
    跨精度对比: FP16 vs INT4 vs AWQ-INT4
    benchmarks 格式: {"fp16": [...], "int4": [...], "awq_int4": [...]}
    """
    if len(benchmarks) < 2:
        return

    print(f"\n\n⚖️ 跨精度速度对比")
    print("─" * 75)

    # 以 medium_100 为准，跨所有模式对比
    modes = list(benchmarks.keys())
    all_keys = set()
    for mode_results in benchmarks.values():
        for r in mode_results:
            all_keys.add(f"{r['prompt']}_{r['output_budget']}")

    for key in sorted(all_keys):
        prompt, budget = key.rsplit("_", 1)
        row = f"  {prompt:<8} max_new={budget:>3} | "
        tps_values = []
        for mode in modes:
            match = [r for r in benchmarks[mode]
                     if r['prompt'] == prompt and str(r['output_budget']) == budget]
            if match:
                tps = match[0]['tok_per_s']
                tps_values.append((mode, tps))
                row += f"[{mode}] {tps:>6.1f} | "

        # 如果有 FP16 做 baseline
        baseline = next((t for m, t in tps_values if 'fp16' in m.lower()), None)
        if baseline and len(tps_values) > 1:
            for m, t in tps_values:
                if 'fp16' not in m.lower():
                    speedup = t / baseline if baseline > 0 else 1
                    row += f" vs FP16: {speedup:.2f}x"

        print(row)


# ═══════════════════════════════════════════════════════════════
# Part 4: 主程序
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Week 13 Day 5: AWQ 代码实战 + 推理速度基准测试"
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--save-dir", default=None)
    parser.add_argument("--concept-only", action="store_true",
                        help="仅显示 AWQ 原理讲解（无 GPU 也能看）")
    parser.add_argument("--quantize-only", action="store_true",
                        help="仅量化，不跑 benchmark")
    parser.add_argument("--benchmark-only", action="store_true",
                        help="仅跑基准测试（需已加载模型）")

    args, _ = parser.parse_known_args()

    # 环境信息
    print(f"\nEnvironment:")
    print(f"  PyTorch: {torch.__version__}")
    print(f"  CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"  GPU: {props.name} ({props.total_memory / 1024**3:.1f} GB)")
    else:
        print(f"  ⚠️  CPU only! AWQ 量化需要 GPU 环境")

    if args.concept_only:
        print_awq_concept()
        return

    if not torch.cuda.is_available():
        print_awq_concept()
        print("\n" + "="*60)
        print("📋 在 GPU 环境执行 AWQ 量化:")
        print(f"   python awq_quantize.py --model {args.model}")
        print(f"\n   推荐: 0.5B 用于学习流程, 7B 用于实际对比")
        return

    # ── 环境检查：autoawq 需要特定的 CUDA kernel ──
    try:
        from awq import AutoAWQForCausalLM
    except ImportError as e:
        print(f"\n❌ autoawq 导入失败: {e}")
        print("   可能原因: autoawq 依赖的 CUDA kernel 与当前环境不兼容")
        print_awq_concept()
        return

    save_dir = args.save_dir or f"/tmp/awq-quantized-{args.model.replace('/', '-')}"

    if args.quantize_only or (not args.benchmark_only):
        # 完整流水线
        result = awq_quantize_pipeline(args.model, save_dir, args.bits, args.group_size)

        # 保存结果
        result_file = os.path.join(save_dir, "awq_quant_results.json")
        with open(result_file, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"\n📄 结果已保存: {result_file}")

    if args.benchmark_only:
        # 从已量化的 AWQ 模型加载 + 基准测试
        from awq import AutoAWQForCausalLM
        from modelscope import AutoTokenizer

        model = AutoAWQForCausalLM.from_quantized(
            save_dir, trust_remote_code=True
        )
        tokenizer = AutoTokenizer.from_pretrained(save_dir, trust_remote_code=True)

        bench_results = run_benchmark(model, tokenizer)
        print_benchmark_table(bench_results)

    print(f"\n✅ AWQ Day 5 完成！")


if __name__ == "__main__":
    main()
