#!/usr/bin/env python3
"""
quantization-lab / inference_benchmark.py
Week 13 Day 5-6: 推理速度基准测试（独立工具）

系统性测试:
  1. 不同输入长度对吞吐量的影响
  2. 不同输出长度对延迟的影响  
  3. Batch size 的影响（如果显存够）
  4. Prefill vs Decode 阶段性能

可以与 quant_compare.py 配合使用：
  quant_compare.py --benchmark  # 基础速度测试
  inference_benchmark.py       # 详细吞吐量分析

运行方式:
    python inference_benchmark.py --model Qwen/Qwen2.5-0.5B-Instruct --mode int4
    python inference_benchmark.py --model Qwen/Qwen2.5-7B-Instruct --modes fp16 int4
"""

import os
import sys
import time
import argparse
import json
import warnings
warnings.filterwarnings("ignore")

import torch
from modelscope import AutoModelForCausalLM, AutoTokenizer
from transformers import BitsAndBytesConfig

# ═══════════════════════════════════════════════════════════════
# Part 1: 基准测试配置
# ═══════════════════════════════════════════════════════════════

# 测试用的不同输入长度
INPUT_LENGTHS = [
    ("tiny", "1+1=?"),
    ("short", "请用一句话介绍北京。"),
    ("medium", "请详细解释什么是机器学习，包括监督学习、无监督学习和强化学习的区别。"),
    ("long", "请详细分析深度学习在自然语言处理领域的应用现状。首先概述深度学习的基本原理，"
             "包括神经网络结构、反向传播和梯度下降。然后讨论在文本分类、机器翻译、"
             "情感分析、问题回答等任务中的具体应用。最后分析当前面临的挑战，包括数据需求、"
             "计算资源、模型可解释性等问题，并展望未来的发展方向。"),
]

# 测试用的不同输出长度
OUTPUT_LENGTHS = [1, 10, 50, 100, 256]

# 量化配置
QUANT_CONFIGS = {
    "fp16": {
        "torch_dtype": torch.float16,
        "device_map": "auto",
    },
    "int8": {
        "quantization_config": BitsAndBytesConfig(load_in_8bit=True),
        "device_map": "auto",
    },
    "int4": {
        "quantization_config": BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        ),
        "device_map": "auto",
    },
}

MODELSCOPE_CACHE = [
    os.path.expanduser("~/.cache/modelscope"),
    "/mnt/workspace/.cache/modelscope",
]


def find_cached(model_name):
    """查找 ModelScope 本地缓存"""
    parts = model_name.split("/")
    for cache in MODELSCOPE_CACHE:
        path = os.path.join(cache, *parts)
        if os.path.isdir(path):
            has_weights = any(
                f.endswith((".bin", ".safetensors"))
                for f in os.listdir(path)
                if os.path.isfile(os.path.join(path, f))
            )
            if has_weights:
                return path
    return model_name  # fallback: 让 SDK 下载


# ═══════════════════════════════════════════════════════════════
# Part 2: 基准测试核心
# ═══════════════════════════════════════════════════════════════

def benchmark_prefill_decode(model, tokenizer, prompt, max_new=100):
    """
    分别测量 Prefill 阶段和 Decode 阶段的耗时。

    Prefill：第一次生成第一个 token 的时间（处理所有输入）
    Decode：之后每个 token 的平均时间
    """
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    # Warmup
    with torch.no_grad():
        _ = model.generate(**inputs, max_new_tokens=10,
                          pad_token_id=tokenizer.eos_token_id)

    # 用 model.forward 手动分步测量
    input_ids = inputs["input_ids"]
    attention_mask = inputs.get("attention_mask", None)

    # Prefill: 一次前向传播处理全部输入
    t0 = time.perf_counter()
    with torch.no_grad():
        past_key_values = None

        # 第一轮: prefill (处理全部输入 token) + 生成第一个 token
        # HuggingFace 生成第一个 token 时自动做 prefill
        first_output = model.generate(
            **inputs,
            max_new_tokens=1,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            return_dict_in_generate=True,
            output_hidden_states=False,
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    prefill_time = time.perf_counter() - t0

    # Decode: 用 KV cache 逐 token 生成
    past_key_values = first_output.past_key_values
    current_input = first_output.sequences[:, -1:]

    decode_times = []
    for _ in range(max_new - 1):
        t0 = time.perf_counter()
        with torch.no_grad():
            output = model(
                input_ids=current_input,
                past_key_values=past_key_values,
                use_cache=True,
            )
            past_key_values = output.past_key_values
            next_token = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            current_input = next_token
            # 检查 EOS
            if next_token.item() == tokenizer.eos_token_id:
                break
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        decode_times.append(time.perf_counter() - t0)

    avg_decode = sum(decode_times) / len(decode_times) if decode_times else 0

    return {
        "input_tokens": inputs["input_ids"].shape[1],
        "prefill_s": round(prefill_time, 4),
        "prefill_tps": round(inputs["input_ids"].shape[1] / prefill_time, 1),
        "decode_tokens": len(decode_times),
        "avg_decode_ms": round(avg_decode * 1000, 2),
        "decode_tps": round(1 / avg_decode, 1) if avg_decode > 0 else 0,
        "total_s": round(prefill_time + sum(decode_times), 2),
    }


def benchmark_varying_input(model, tokenizer, warmup=2, runs=5):
    """
    测试不同输入长度对推理速度的影响。
    固定 max_new_tokens=50，变化输入长度。
    """
    print(f"\n📊 不同输入长度的吞吐量测试 (max_new=50)")
    print("─" * 60)

    results = []
    for name, prompt in INPUT_LENGTHS:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        input_len = inputs["input_ids"].shape[1]

        # Warmup
        for _ in range(warmup):
            with torch.no_grad():
                _ = model.generate(**inputs, max_new_tokens=50,
                                  do_sample=False,
                                  pad_token_id=tokenizer.eos_token_id)

        # 正式测试
        times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            with torch.no_grad():
                output = model.generate(**inputs, max_new_tokens=50,
                                       do_sample=False,
                                       pad_token_id=tokenizer.eos_token_id)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)

        avg_t = sum(times) / len(times)
        n_gen = output.shape[1] - input_len
        tps = n_gen / avg_t if avg_t > 0 else 0

        results.append({
            "name": name,
            "input_len": input_len,
            "output_len": n_gen,
            "avg_s": round(avg_t, 3),
            "tok_per_s": round(tps, 1),
        })

        print(f"  {name:<10} 输入 {input_len} tokens → "
              f"生成 {n_gen} tokens / {avg_t:.3f}s = {tps:.1f} tok/s")

    return results


def benchmark_varying_output(model, tokenizer, warmup=2, runs=5):
    """
    测试不同输出长度对延迟的影响。
    固定输入 (medium prompt)，变化 max_new_tokens。
    """
    prompt = INPUT_LENGTHS[2][1]  # medium prompt
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]

    print(f"\n📊 不同输出长度的时间增长 (输入 {input_len} tokens)")
    print("─" * 60)

    results = []
    for budget in OUTPUT_LENGTHS:
        # Warmup
        for _ in range(warmup):
            with torch.no_grad():
                _ = model.generate(**inputs, max_new_tokens=budget,
                                  do_sample=False,
                                  pad_token_id=tokenizer.eos_token_id)

        # 正式测试
        times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            with torch.no_grad():
                output = model.generate(**inputs, max_new_tokens=budget,
                                       do_sample=False,
                                       pad_token_id=tokenizer.eos_token_id)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)

        avg_t = sum(times) / len(times)
        n_gen = output.shape[1] - input_len
        tps = n_gen / avg_t if avg_t > 0 else 0

        results.append({
            "max_new": budget,
            "actual_gen": n_gen,
            "avg_s": round(avg_t, 3),
            "tok_per_s": round(tps, 1),
            "ms_per_token": round(avg_t / n_gen * 1000, 1) if n_gen > 0 else 0,
        })

        print(f"  max_new={budget:>3} → "
              f"生成 {n_gen} tokens / {avg_t:.3f}s = {tps:.1f} tok/s "
              f"({avg_t/n_gen*1000:.1f}ms/token)" if n_gen > 0 else
              f"  max_new={budget:>3} → 0 tokens (跳过)")

    return results


def benchmark_throughput_sweep(model, tokenizer, runs=3):
    """
    综合扫描：所有输入 × 所有输出
    """
    print(f"\n📊 综合扫描 (输入长度 × 输出长度)")
    print("─" * 70)

    results = []
    for iname, prompt in INPUT_LENGTHS:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        input_len = inputs["input_ids"].shape[1]

        for budget in OUTPUT_LENGTHS:
            times = []
            for _ in range(runs):
                t0 = time.perf_counter()
                with torch.no_grad():
                    output = model.generate(
                        **inputs, max_new_tokens=budget,
                        do_sample=False,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                times.append(time.perf_counter() - t0)

            avg_t = sum(times) / len(times)
            n_gen = output.shape[1] - input_len
            tps = n_gen / avg_t if avg_t > 0 else 0

            results.append({
                "input": iname,
                "input_len": input_len,
                "max_new": budget,
                "actual_gen": n_gen,
                "avg_s": round(avg_t, 3),
                "tok_per_s": round(tps, 1),
            })

    return results


def print_sweep_table(results):
    """打印综合扫描结果表格"""
    print(f"\n      ", end="")
    for budget in OUTPUT_LENGTHS:
        print(f"new={budget:>3}  ", end="")
    print()

    current_input = None
    for r in results:
        if r["input"] != current_input:
            if current_input is not None:
                print()
            current_input = r["input"]
            print(f"  {r['input']:<9} (in={r['input_len']:>3})", end="")
        print(f" {r['tok_per_s']:>7.1f}", end="")
    print()


# ═══════════════════════════════════════════════════════════════
# Part 3: 跨模式对比
# ═══════════════════════════════════════════════════════════════

def run_all_benchmarks(model, tokenizer, label=""):
    """运行全套基准测试"""
    print(f"\n{'='*60}")
    print(f"🧪 全套基准测试 [{label}]")
    print(f"{'='*60}")

    # 1. Prefill vs Decode
    print(f"\n1️⃣  Prefill vs Decode 分析")
    pd = benchmark_prefill_decode(model, tokenizer, INPUT_LENGTHS[2][1])
    print(f"  Prefill: {pd['prefill_s']}s ({pd['prefill_tps']} tok/s, "
          f"{pd['input_tokens']} tokens)")
    print(f"  Decode:  {pd['avg_decode_ms']}ms/token ({pd['decode_tps']} tok/s, "
          f"{pd['decode_tokens']} tokens)")
    print(f"  总计:    {pd['total_s']}s")

    # 2. 不同输入长度
    print(f"\n2️⃣  输入长度影响")
    vi = benchmark_varying_input(model, tokenizer)

    # 3. 不同输出长度
    print(f"\n3️⃣  输出长度影响")
    vo = benchmark_varying_output(model, tokenizer)

    # 4. 综合扫描
    sweep = benchmark_throughput_sweep(model, tokenizer)
    print_sweep_table(sweep)

    return {
        "prefill_decode": pd,
        "varying_input": vi,
        "varying_output": vo,
        "sweep": sweep,
    }


# ═══════════════════════════════════════════════════════════════
# Part 4: 主程序
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="推理速度基准测试"
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--modes", nargs="+",
                        default=["fp16", "int4"],
                        choices=["fp16", "int8", "int4"])
    parser.add_argument("--skip-prefill", action="store_true")
    parser.add_argument("--quick", action="store_true",
                        help="快速模式：减少测试组合")
    parser.add_argument("--output", default=None, help="JSON 输出文件")

    args, _ = parser.parse_known_args()

    print(f"\nEnvironment:")
    print(f"  PyTorch: {torch.__version__}")
    print(f"  CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"  GPU: {props.name} ({props.total_memory / 1024**3:.1f} GB)")
    else:
        print(f"  ⚠️  CPU only! 基准测试需要在 GPU 上运行才有意义")
        print(f"\n📋 在 GPU 环境执行:")
        print(f"   python inference_benchmark.py --model {args.model} --modes fp16 int4")
        return

    all_results = {}

    for mode in args.modes:
        print(f"\n\n{'#'*60}")
        print(f"# MODE: {mode.upper()}")
        print(f"{'#'*60}")

        # 加载模型
        cfg = QUANT_CONFIGS[mode]
        model_path = find_cached(args.model)

        t0 = time.time()
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=cfg.get("torch_dtype", torch.float16),
            quantization_config=cfg.get("quantization_config", None),
            device_map="auto",
            trust_remote_code=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        load_time = time.time() - t0

        # 模型大小
        total_gb = sum(
            p.numel() * p.element_size() for p in model.parameters()
        ) / (1024**3)

        print(f"  模型大小: {total_gb:.1f} GB | 加载耗时: {load_time:.1f}s")

        # 运行全套基准测试
        bench = run_all_benchmarks(model, tokenizer, label=mode)

        bench["model_size_gb"] = round(total_gb, 1)
        bench["load_time_s"] = round(load_time, 1)
        all_results[mode] = bench

        del model, tokenizer
        torch.cuda.empty_cache()

    # 跨模式对比
    if len(all_results) > 1:
        print(f"\n\n{'='*60}")
        print(f"⚖️ 跨模式对比")
        print(f"{'='*60}")

        for mode, data in all_results.items():
            pd = data["prefill_decode"]
            print(f"\n  [{mode.upper():>4}] 大小: {data['model_size_gb']} GB | "
                  f"加载: {data['load_time_s']}s")
            print(f"        Prefill: {pd['prefill_s']}s | "
                  f"Decode: {pd['avg_decode_ms']}ms/tok")

        # 用 medium prompt 对比
        print(f"\n  Medium prompt (max_new=100) 吞吐量对比:")
        for mode, data in all_results.items():
            for r in data["varying_output"]:
                if r["max_new"] == 100:
                    print(f"    [{mode.upper():>4}] {r['tok_per_s']} tok/s "
                          f"({r['avg_s']}s, {r['ms_per_token']}ms/tok)")
                    break

    # 保存结果
    if args.output:
        class NpEncoder(json.JSONEncoder):
            def default(self, obj):
                return str(obj)
        with open(args.output, "w") as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False, cls=NpEncoder)
        print(f"\n📄 结果已保存: {args.output}")

    print(f"\n✅ 基准测试完成！")


if __name__ == "__main__":
    main()
