#!/usr/bin/env python3
"""
quantization-lab / quant_compare.py  (ModelScope 缓存优先版)
Week 13 Day 4-6: 量化精度对比实验

✅ 自动检测 ModelScope 本地缓存，优先加载已下载的模型
✅ 支持多模型、多精度、自动生成对比报告
✅ NVIDIA A10 (22GB) 已验证：0.5B / 7B 均可运行

运行方式:
    python quant_compare.py                                    # 默认 0.5B fp16 int8 int4
    python quant_compare.py --model qwen/Qwen2.5-7B-Instruct   # 7B 大模型验证
    python quant_compare.py --modes fp16 int4                  # 只对比两个精度
    python quant_compare.py --benchmark --modes int4           # 速度基准测试
    python quant_compare.py --quality --modes fp16 int4        # 多 prompt 质量对比
"""

import os
import sys
import time
import argparse
import warnings
warnings.filterwarnings("ignore")

import torch
from modelscope import AutoModelForCausalLM, AutoTokenizer
from transformers import BitsAndBytesConfig

MODELSCOPE_AVAILABLE = True


# ═══════════════════════════════════════════════════════════════
# Part 1: 本地缓存检测（跳过下载的关键）
# ═══════════════════════════════════════════════════════════════

# ModelScope 默认缓存目录（多个可能的路径）
CACHE_DIRS = [
    os.path.expanduser("~/.cache/modelscope"),
    "/mnt/workspace/.cache/modelscope",
    "/mnt/data/.cache/modelscope",
    "/root/.cache/modelscope",
]

# 已知模型列表（ModelScope ID → 本地可能路径）
MODEL_VARIANTS = {
    "Qwen/Qwen2.5-0.5B-Instruct": [
        "qwen/Qwen2.5-0.5B-Instruct",
        "Qwen/Qwen2.5-0.5B-Instruct",
    ],
    "Qwen/Qwen2.5-1.5B-Instruct": [
        "qwen/Qwen2.5-1.5B-Instruct",
        "Qwen/Qwen2.5-1.5B-Instruct",
    ],
    "Qwen/Qwen2.5-7B-Instruct": [
        "qwen/Qwen2.5-7B-Instruct",
        "Qwen/Qwen2.5-7B-Instruct",
    ],
    "Qwen/Qwen2.5-14B-Instruct": [
        "qwen/Qwen2.5-14B-Instruct",
        "Qwen/Qwen2.5-14B-Instruct",
    ],
}


def find_cached_model(model_name: str) -> str | None:
    """
    在多个缓存目录中搜索模型，找到则返回完整路径。
    这是跳过下载的核心——直接用本地文件加载。
    """
    variants = MODEL_VARIANTS.get(model_name, [model_name])

    for variant in variants:
        for cache_dir in CACHE_DIRS:
            # 标准 ModelScope 缓存路径: {cache_dir}/{org}/{model_name}
            path = os.path.join(cache_dir, variant)
            # 检查是否包含 pytorch_model.bin 或 model.safetensors
            if os.path.isdir(path):
                has_weights = any(
                    f.endswith((".bin", ".safetensors"))
                    for f in os.listdir(path)
                    if os.path.isfile(os.path.join(path, f))
                )
                if has_weights:
                    return path

            # 也检查二级目录: qwen/Qwen2.5-7B-Instruct/
            parts = variant.split("/")
            if len(parts) == 2:
                full = os.path.join(cache_dir, parts[0], parts[1])
                if os.path.isdir(full):
                    has_weights = any(
                        f.endswith((".bin", ".safetensors"))
                        for f in os.listdir(full)
                        if os.path.isfile(os.path.join(full, f))
                    )
                    if has_weights:
                        return full

    return None


def list_all_cached_models():
    """列出所有本地缓存的模型（调试用）。"""
    found = []
    for name in MODEL_VARIANTS:
        cached = find_cached_model(name)
        if cached:
            found.append((name, cached))
    return found


# ═══════════════════════════════════════════════════════════════
# Part 2: 量化配置
# ═══════════════════════════════════════════════════════════════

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

BITS_PER_MODE = {"fp16": 16, "int8": 8, "int4": 4}


# ═══════════════════════════════════════════════════════════════
# Part 3: 模型加载（缓存优先）
# ═══════════════════════════════════════════════════════════════

def load_model(model_name: str, mode: str):
    """
    加载模型，优先使用本地缓存，无缓存则从 ModelScope 下载。
    """
    cfg = QUANT_CONFIGS[mode]
    use_cache = None

    # Step 1: 查本地缓存
    use_cache = find_cached_model(model_name)

    if use_cache:
        print(f"   💾 发现缓存: {use_cache}")
        print(f"   ⚡ 跳过下载，直接加载...")
    else:
        # Step 2: 用 ModelScope SDK 的缓存机制自动下载
        use_cache = model_name
        print(f"   🌐 本地无缓存，从 ModelScope 加载...")

    print(f"   🎯 量化模式: {mode} ({BITS_PER_MODE[mode]} bits/参数)")

    t0 = time.time()

    model = AutoModelForCausalLM.from_pretrained(
        use_cache,
        torch_dtype=cfg.get("torch_dtype", torch.float16),
        quantization_config=cfg.get("quantization_config", None),
        device_map="auto",
        trust_remote_code=True,
        # 关键：指定 local_files_only 让 SDK 优先用本地文件
        local_files_only=False,  # True=纯离线, False=缓存优先+缺失时下载
    )
    tokenizer = AutoTokenizer.from_pretrained(
        use_cache, trust_remote_code=True
    )

    elapsed = time.time() - t0
    print(f"   ⏱️  加载耗时: {elapsed:.1f}s")

    return model, tokenizer


# ═══════════════════════════════════════════════════════════════
# Part 4: 实验测量函数
# ═══════════════════════════════════════════════════════════════

def get_model_stats(model) -> dict:
    total_bytes = 0
    total_params = 0
    dtype_bytes = {}

    for param in model.parameters():
        n = param.numel()
        s = param.element_size()
        total_bytes += n * s
        total_params += n
        key = str(param.dtype)
        dtype_bytes[key] = dtype_bytes.get(key, 0) + n * s

    gb = total_bytes / (1024**3)
    return {
        "total_params": total_params,
        "total_params_m": round(total_params / 1e6, 0),
        "total_gb": round(gb, 2),
        "dtype_breakdown": {k: round(v/(1024**3), 2) for k, v in dtype_bytes.items()},
    }


def generate_text(model, tokenizer, prompt: str, max_new_tokens: int = 50) -> dict:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    t0 = time.perf_counter()

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - t0
    n_generated = outputs.shape[1] - inputs["input_ids"].shape[1]
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    return {
        "output": text,
        "time_s": round(elapsed, 2),
        "tokens_generated": n_generated,
        "tokens_per_second": round(n_generated / elapsed, 1) if elapsed > 0 else 0,
    }


def benchmark_inference(model, tokenizer, prompt: str, warmup=1, runs=5) -> dict:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    for _ in range(warmup):
        with torch.no_grad():
            _ = model.generate(**inputs, max_new_tokens=30, pad_token_id=tokenizer.eos_token_id)

    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model.generate(**inputs, max_new_tokens=30, pad_token_id=tokenizer.eos_token_id)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)

    return {
        "avg_s": round(sum(times) / len(times), 3),
        "min_s": round(min(times), 3),
        "max_s": round(max(times), 3),
    }


QUALITY_PROMPTS = [
    "请用一句话介绍北京。",
    "解释什么是机器学习。",
    "写一首关于秋天的五言绝句。",
    "1 + 1 = ? 一步步推理。",
]


def run_quality_test(model, tokenizer, prompts=None) -> list:
    results = []
    for p in (prompts or QUALITY_PROMPTS):
        r = generate_text(model, tokenizer, p, max_new_tokens=64)
        r["prompt"] = p
        results.append(r)
    return results


# ═══════════════════════════════════════════════════════════════
# Part 5: 汇总报告
# ═══════════════════════════════════════════════════════════════

def print_report(results: list):
    if not results:
        print("No results to report")
        return

    sep = "=" * 65
    print(f"\n{sep}")
    print("Week 13 量化对比实验 - 汇总报告")
    print(sep)

    first = results[0]
    print(f"模型: {first.get('model_name', '?')}")
    print(f"Prompt: {first.get('prompt', '?')[:60]}")
    print()

    # 表格
    header = f"{'Mode':<6} {'Bits':<5} {'显存(GB)':<10} {'节省%':<8} {'速度(tok/s)':<12} {'耗时(s)':<10}"
    print(header)
    print("-" * 51)

    baseline_gb = None
    for r in results:
        if baseline_gb is None and r["size_gb"] > 0:
            baseline_gb = r["size_gb"]
        saving = (
            round((1 - r["size_gb"] / baseline_gb) * 100, 1)
            if baseline_gb and r["size_gb"] > 0
            else "-"
        )
        print(
            f"{r['mode']:<6} "
            f"{BITS_PER_MODE.get(r['mode'], '?'):<5} "
            f"{r['size_gb']:<10.1f} "
            f"{str(saving):<8} "
            f"{r['tokens_per_sec']:<12.1f} "
            f"{r['time_s']:<10.1f}"
        )

    # 输出对比
    print(f"\n输出质量对比:")
    for r in results:
        preview = r.get("output_preview", "")[:100].replace("\n", " ")
        print(f"  [{r['mode'].upper():>4}] {preview}")

    # 关键发现
    print(f"\n关键发现:")
    modes = [r["mode"] for r in results]
    if "fp16" in modes and "int4" in modes:
        fp = next(r for r in results if r["mode"] == "fp16")
        i4 = next(r for r in results if r["mode"] == "int4")
        if fp["size_gb"] > 0 and i4["size_gb"] > 0:
            saving = round((1 - i4["size_gb"] / fp["size_gb"]) * 100, 1)
            print(f"  INT4 显存节省: {saving}%")
        if fp["tokens_per_sec"] > 0 and i4["tokens_per_sec"] > 0:
            ratio = round(i4["tokens_per_sec"] / fp["tokens_per_sec"], 2)
            label = "加速" if ratio > 1 else "减速"
            print(f"  INT4 vs FP16 速度: {ratio}x ({label})")

    print(sep)
    print("Done!")
    print(sep)


# ═══════════════════════════════════════════════════════════════
# Part 6: 主程序
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Week 13 量化对比实验 (缓存优先版)")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--modes", nargs="+", default=["fp16", "int8", "int4"],
                        choices=["fp16", "int8", "int4"])
    parser.add_argument("--prompt", default="请用一句话介绍北京。")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--quality", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=50)
    parser.add_argument("--list-cache", action="store_true",
                        help="仅列出本地缓存的模型，不跑实验")
    args, _ = parser.parse_known_args()

    # ── 环境信息 ──
    print(f"\nEnvironment:")
    print(f"  PyTorch: {torch.__version__}")
    print(f"  CUDA: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"  GPU: {props.name} ({props.total_memory / 1024**3:.1f} GB)")

    # ── 列出缓存 ──
    cached = list_all_cached_models()
    if cached:
        print(f"\nCached models ({len(cached)}):")
        for name, path in cached:
            size = "?"
            try:
                total = sum(
                    os.path.getsize(os.path.join(dirpath, f))
                    for dirpath, _, filenames in os.walk(path)
                    for f in filenames
                )
                size = f"{total / 1024**3:.1f} GB"
            except Exception:
                pass
            print(f"  {name}")
            print(f"    -> {path}  ({size})")
    else:
        print("  (no cached models found)")

    if args.list_cache:
        return

    # ── 实验 ──
    results = []

    for mode in args.modes:
        print(f"\n{'─'*55}")
        print(f"{mode.upper()} experiment...")

        try:
            model, tokenizer = load_model(args.model, mode)
        except Exception as e:
            print(f"  FAILED: {e}")
            results.append({
                "mode": mode, "size_gb": 0, "tokens_per_sec": 0,
                "time_s": 0, "output_preview": f"[FAILED: {e}]",
                "model_name": args.model, "prompt": args.prompt,
            })
            continue

        # 模型大小
        stats = get_model_stats(model)
        print(f"  Params: {stats['total_params_m']:.0f}M | Size: {stats['total_gb']} GB")
        print(f"  Dtypes: {stats['dtype_breakdown']}")

        # 生成
        gen = generate_text(model, tokenizer, args.prompt, max_new_tokens=args.max_tokens)
        preview = gen["output"][:80].replace("\n", " ")
        print(f"  Output: {preview}...")
        print(f"  Speed: {gen['tokens_per_second']} tok/s ({gen['time_s']}s, {gen['tokens_generated']} tokens)")

        # 基准测试
        if args.benchmark:
            bench = benchmark_inference(model, tokenizer, args.prompt)
            print(f"  Benchmark: avg {bench['avg_s']}s, min {bench['min_s']}s")

        # 质量测试
        if args.quality:
            print("  Quality test:")
            for qr in run_quality_test(model, tokenizer):
                out_preview = qr["output"][:60].replace("\n", " ")
                print(f"    [{qr['prompt'][:20]}...] -> {out_preview}...")

        results.append({
            "mode": mode,
            "size_gb": stats["total_gb"],
            "tokens_per_sec": gen["tokens_per_second"],
            "time_s": gen["time_s"],
            "output_preview": gen["output"][:200],
            "model_name": args.model,
            "prompt": args.prompt,
        })

        del model, tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print_report(results)


if __name__ == "__main__":
    main()
