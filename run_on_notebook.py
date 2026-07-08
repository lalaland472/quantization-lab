#!/usr/bin/env python3
"""
quantization-lab / run_on_notebook.py
在 ModelScope Notebook GPU 环境执行:
  1. AWQ 量化 Qwen2.5-7B-Instruct
  2. 推理速度基准测试 (FP16 vs INT4)
  3. 汇总导出结果

直接复制整个脚本到 Notebook cell 执行即可。
"""

import os, sys, time, json
import torch
import warnings
warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════
# Config
# ═══════════════════════════════════════════════════════════════

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
SAVE_DIR = "/mnt/workspace/awq-quantized-qwen7b"
RESULTS_FILE = "/mnt/workspace/benchmark_results.json"

# 如果想要快一点，改小模型
# MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
# SAVE_DIR = "/mnt/workspace/awq-quantized-qwen0.5b"

print("=" * 60)
print("quantization-lab 完整实验验证")
print(f"模型: {MODEL_ID}")
print("=" * 60)

# ═══════════════════════════════════════════════════════════════
# Check GPU
# ═══════════════════════════════════════════════════════════════

print(f"\n🔍 环境检查")
print(f"  PyTorch: {torch.__version__}")
print(f"  CUDA:    {torch.cuda.is_available()}")
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f"  GPU {i}: {props.name} ({props.total_memory/1024**3:.1f} GB)")
else:
    print("  ❌ 无 GPU，退出")
    sys.exit(1)

# ═══════════════════════════════════════════════════════════════
# 本地缓存检测（跳过下载的关键）
# ═══════════════════════════════════════════════════════════════

CACHE_DIRS = [
    os.path.expanduser("~/.cache/modelscope"),
    "/mnt/workspace/.cache/modelscope",
    "/mnt/data/.cache/modelscope",
    "/root/.cache/modelscope",
]

def find_cached_model(model_name):
    """在 ModelScope 缓存目录中查找已下载的模型"""
    parts = model_name.split("/")
    for cache_dir in CACHE_DIRS:
        # 先直接拼路径
        path = os.path.join(cache_dir, *parts)
        if os.path.isdir(path):
            for f in os.listdir(path):
                if f.endswith((".safetensors", ".bin")):
                    return path
        # 再看两级子目录
        for root, dirs, files in os.walk(cache_dir):
            for d in dirs:
                if d == parts[-1]:
                    full = os.path.join(root, d)
                    for ff in os.listdir(full):
                        if ff.endswith((".safetensors", ".bin")):
                            return full
    return None  # 找不到就从 ModelScope 下载


print("\n📦 查找本地缓存...")
base_path = find_cached_model(MODEL_ID)
if base_path:
    print(f"   ✅ 发现缓存: {base_path}")
else:
    print(f"   🌐 无缓存，从 ModelScope 下载...")
    from modelscope import snapshot_download
    base_path = snapshot_download(MODEL_ID)
    print(f"   💾 下载完成: {base_path}")


# ═══════════════════════════════════════════════════════════════
# Step 1: AWQ 量化
# ═══════════════════════════════════════════════════════════════

print(f"\n{'#'*60}")
print(f"# Step 1: AWQ 量化")
print(f"{'#'*60}")

from awq import AutoAWQForCausalLM
from modelscope import AutoTokenizer

# 加载模型（使用缓存路径，跳过下载）
print(f"\n1.1 加载基座模型: {base_path}")

# 加载模型
print("\n1.2 加载模型...")
t0 = time.time()
model = AutoAWQForCausalLM.from_pretrained(
    base_path,
    trust_remote_code=True,
    safetensors=True,
)
tokenizer = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True)
load_time = time.time() - t0
print(f"   耗时: {load_time:.1f}s")

# AWQ 量化
print("\n1.3 AWQ 量化 (bits=4, group_size=128)...")
print("   操作: 构建校准数据 → 计算通道显著性 → 保护显著通道 → INT4量化")

# ⚠️ 国内网络不通 HF，用本地文本做校准（避免 calib_data='pileval' 下载失败）
calib_texts = [
    "The quick brown fox jumps over the lazy dog. " * 20,
    "Machine learning is a subset of artificial intelligence. " * 20,
    "Transformers have revolutionized natural language processing. " * 20,
    "人工智能正在改变我们与计算机交互的方式。" * 20,
    "量化技术可以显著减少模型的显存占用和推理时间。" * 20,
    "大语言模型通过预训练学习语言的内在规律。" * 20,
    "深度学习是机器学习的一个重要分支，使用多层神经网络。" * 20,
    "自然语言处理是人工智能领域的核心研究方向之一。" * 20,
]

t0 = time.time()

quant_config = {
    "zero_point": True,
    "q_group_size": 128,
    "w_bit": 4,
    "version": "GEMM",
}

# 用本地校准数据（不需要 HF 网络）
model.quantize(
    tokenizer,
    quant_config=quant_config,
    calib_data=calib_texts,  # 直接传文本列表，不走 HF
)
quant_time = time.time() - t0
print(f"   耗时: {quant_time:.1f}s")

# 保存
print(f"\n1.4 保存到 {SAVE_DIR}...")
os.makedirs(SAVE_DIR, exist_ok=True)
model.save_quantized(SAVE_DIR)
tokenizer.save_pretrained(SAVE_DIR)

total_size = 0
for dirpath, _, filenames in os.walk(SAVE_DIR):
    for f in filenames:
        total_size += os.path.getsize(os.path.join(dirpath, f))
model_size_gb = total_size / (1024**3)

print(f"   文件大小: {model_size_gb:.2f} GB")

awq_result = {
    "method": "AWQ",
    "bits": 4,
    "group_size": 128,
    "load_time_s": round(load_time, 1),
    "quant_time_s": round(quant_time, 1),
    "file_size_gb": round(model_size_gb, 2),
}

del model
torch.cuda.empty_cache()

# ⚠️ autoawq 0.2.x + transformers 新版兼容性修复：
# 不用 from_quantized，改用标准 from_pretrained 加载量化模型
print(f"\n{'#'*60}")
print(f"# Step 2: AWQ 模型推理验证")
print(f"{'#'*60}")

print("  加载 AWQ 量化模型...")
try:
    # 方案 A: gptqmodel 加载 AWQ 模型（兼容性最好）
    import importlib, subprocess, sys
    if importlib.util.find_spec("gptqmodel") is None:
        print("   安装 gptqmodel...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "gptqmodel", "-q"])
    from gptqmodel import GPTQModel
    model = GPTQModel.from_quantized(SAVE_DIR, device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained(SAVE_DIR, trust_remote_code=True)
    print("   ✅ 方案 A: gptqmodel 加载成功")
except Exception as e:
    print(f"   所有方案均失败: {e}")
    print("   ⚠️ AWQ 推理跳过，继续 benchmark")
    model = None

awq_infer_results = []
if model is not None:

    prompts = [
        "请用一句话介绍北京。",
        "解释什么是机器学习。",
        "写一首关于秋天的五言绝句。",
    ]

    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt").cuda()

        t0 = time.perf_counter()
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=50,
                                    do_sample=True, temperature=0.7)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        text = tokenizer.decode(output[0], skip_special_tokens=True)
        n_gen = output.shape[1] - inputs["input_ids"].shape[1]
        tps = n_gen / elapsed

        awq_infer_results.append({
            "prompt": prompt,
            "output": text,
            "tokens": n_gen,
            "time_s": round(elapsed, 3),
            "tok_per_s": round(tps, 1),
        })
        print(f"  [{prompt[:20]}...] {tps:.1f} tok/s → {text[:60]}...")

    del model
else:
    print("  ⚠️ AWQ 推理跳过（加载失败）")

# ═══════════════════════════════════════════════════════════════
# Step 3: 推理基准测试 — FP16 vs INT4
# ═══════════════════════════════════════════════════════════════

print(f"\n{'#'*60}")
print(f"# Step 3: 推理速度基准测试 (FP16 vs INT4)")
print(f"{'#'*60}")

from modelscope import AutoModelForCausalLM, AutoTokenizer as MsTokenizer
from transformers import BitsAndBytesConfig

BENCHMARK_PROMPTS = {
    "tiny": "1+1=?",
    "short": "请用一句话介绍北京。",
    "medium": "请详细解释什么是机器学习，包括监督学习、无监督学习和强化学习的区别。",
    "long": "请详细分析深度学习在自然语言处理领域的应用现状。首先概述深度学习的基本原理，"
            "包括神经网络结构、反向传播和梯度下降。然后讨论在文本分类、机器翻译、"
            "情感分析、问题回答等任务中的具体应用。最后分析当前面临的挑战。",
}

OUTPUT_BUDGETS = [1, 10, 50, 100, 200]

def benchmark_mode(model_id, mode, warmup=2, runs=5):
    """对一种模式运行全套基准测试"""
    print(f"\n  ── {mode.upper()} ──")

    if mode == "fp16":
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float16, device_map="auto",
            trust_remote_code=True)
    elif mode == "int4":
        model = AutoModelForCausalLM.from_pretrained(
            model_id, device_map="auto",
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            ),
            trust_remote_code=True)

    tokenizer = MsTokenizer.from_pretrained(model_id, trust_remote_code=True)

    # 模型大小
    total_gb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1024**3
    print(f"  大小: {total_gb:.1f} GB")

    results = []

    for pname, prompt in BENCHMARK_PROMPTS.items():
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        in_len = inputs["input_ids"].shape[1]

        for budget in OUTPUT_BUDGETS:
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
                    out = model.generate(**inputs, max_new_tokens=budget,
                                         do_sample=False,
                                         pad_token_id=tokenizer.eos_token_id)
                torch.cuda.synchronize()
                times.append(time.perf_counter() - t0)

            avg_t = sum(times) / len(times)
            n_gen = out.shape[1] - in_len
            tps = n_gen / avg_t if avg_t > 0 else 0

            results.append({
                "mode": mode,
                "prompt": pname,
                "input_tokens": in_len,
                "output_budget": budget,
                "actual_tokens": n_gen,
                "avg_s": round(avg_t, 3),
                "tok_per_s": round(tps, 1),
                "min_s": round(min(times), 3),
                "max_s": round(max(times), 3),
            })

    del model
    torch.cuda.empty_cache()
    return results, total_gb

# 运行 FP16 和 INT4 基准测试
fp16_results, fp16_gb = benchmark_mode(base_path, "fp16")
int4_results, int4_gb = benchmark_mode(base_path, "int4")

# ═══════════════════════════════════════════════════════════════
# Step 4: Prefill vs Decode 分析
# ═══════════════════════════════════════════════════════════════

print(f"\n{'#'*60}")
print(f"# Step 4: Prefill vs Decode 分析")
print(f"{'#'*60}")

def analyze_prefill_decode(model_id, mode):
    print(f"\n  ── {mode.upper()} ──")

    if mode == "fp16":
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float16, device_map="auto",
            trust_remote_code=True)
    elif mode == "int4":
        model = AutoModelForCausalLM.from_pretrained(
            model_id, device_map="auto",
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True),
            trust_remote_code=True)

    tokenizer = MsTokenizer.from_pretrained(model_id, trust_remote_code=True)
    prompt = BENCHMARK_PROMPTS["medium"]
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    in_len = inputs["input_ids"].shape[1]

    # Prefill: 只生成第一个 token
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out_first = model.generate(
            **inputs, max_new_tokens=1, do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            return_dict_in_generate=True)
        past_kv = out_first.past_key_values
        next_token = out_first.sequences[:, -1:]
    torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t0

    # Decode: 用 KV cache 逐 token
    decode_times = []
    for _ in range(99):  # 共生成 100 tokens
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model(input_ids=next_token, past_key_values=past_kv, use_cache=True)
            past_kv = out.past_key_values
            next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        torch.cuda.synchronize()
        decode_times.append(time.perf_counter() - t0)

    avg_decode_ms = (sum(decode_times) / len(decode_times)) * 1000
    decode_tps = 1000 / avg_decode_ms

    print(f"   输入: {in_len} tokens")
    print(f"   Prefill: {prefill_s*1000:.1f}ms ({in_len/prefill_s:.0f} tok/s)")
    print(f"   Decode:  {avg_decode_ms:.1f}ms/tok ({decode_tps:.0f} tok/s)")
    print(f"   总计:    {(prefill_s+sum(decode_times))*1000:.0f}ms")

    del model
    torch.cuda.empty_cache()
    return {
        "mode": mode, "input_tokens": in_len,
        "prefill_ms": round(prefill_s * 1000, 1),
        "prefill_tps": round(in_len / prefill_s, 0),
        "decode_ms_per_tok": round(avg_decode_ms, 1),
        "decode_tps": round(decode_tps, 0),
        "total_ms": round((prefill_s + sum(decode_times)) * 1000, 0),
    }

pd_fp16 = analyze_prefill_decode(base_path, "fp16")
pd_int4 = analyze_prefill_decode(base_path, "int4")

# ═══════════════════════════════════════════════════════════════
# Step 5: 汇总 + 保存
# ═══════════════════════════════════════════════════════════════

print(f"\n{'#'*60}")
print(f"# Step 5: 汇总报告")
print(f"{'#'*60}")

# 找到 medium prompt, max_new=100 的数据做对比
def find_row(results, prompt, budget):
    for r in results:
        if r["prompt"] == prompt and r["output_budget"] == budget:
            return r
    return None

fp_medium = find_row(fp16_results, "medium", 100)
i4_medium = find_row(int4_results, "medium", 100)

all_results = {
    "config": {
        "model": MODEL_ID,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A",
    },
    "awq": {
        **awq_result,
        "inference_samples": awq_infer_results,
    },
    "benchmark_fp16": {"size_gb": round(fp16_gb, 1), "results": fp16_results},
    "benchmark_int4": {"size_gb": round(int4_gb, 1), "results": int4_results},
    "prefill_decode": {"fp16": pd_fp16, "int4": pd_int4},
}

# 关键对比
if fp_medium and i4_medium:
    print(f"\n  ⚖️ 关键对比 (medium prompt, max_new=100)")
    print(f"  {'指标':<20} {'FP16':<15} {'INT4':<15} {'变化':<15}")
    print(f"  {'─'*60}")
    print(f"  {'显存':<20} {fp16_gb:<14.1f} GB {int4_gb:<14.1f} GB "
          f"省 {(1-int4_gb/fp16_gb)*100:.0f}%")
    print(f"  {'速度':<20} {fp_medium['tok_per_s']:<14.1f} tok/s "
          f"{i4_medium['tok_per_s']:<14.1f} tok/s "
          f"{i4_medium['tok_per_s']/fp_medium['tok_per_s']:.1f}x")
    print(f"  {'耗时':<20} {fp_medium['avg_s']:<14.3f}s "
          f"{i4_medium['avg_s']:<14.3f}s -")

    if "fp16" in all_results["prefill_decode"] and "int4" in all_results["prefill_decode"]:
        print(f"  {'Prefill':<20} {pd_fp16['prefill_ms']:<14.1f}ms "
              f"{pd_int4['prefill_ms']:<14.1f}ms -")
        print(f"  {'Decode':<20} {pd_fp16['decode_ms_per_tok']:<14.1f}ms/tok "
              f"{pd_int4['decode_ms_per_tok']:<14.1f}ms/tok -")

    all_results["summary"] = {
        "fp16_size_gb": round(fp16_gb, 1),
        "int4_size_gb": round(int4_gb, 1),
        "size_saving_pct": round((1 - int4_gb / fp16_gb) * 100, 1),
        "fp16_tps_medium100": fp_medium["tok_per_s"],
        "int4_tps_medium100": i4_medium["tok_per_s"],
        "speed_ratio": round(i4_medium["tok_per_s"] / fp_medium["tok_per_s"], 2),
    }

# 保存
with open(RESULTS_FILE, "w", encoding="utf-8") as f:
    json.dump(all_results, f, ensure_ascii=False, indent=2)

print(f"\n  📄 结果已保存: {RESULTS_FILE}")
print(f"\n{'='*60}")
print("✅ 全部实验完成！")
print(f"{'='*60}")
print(f"\n📋 运行摘要:")
print(f"  AWQ 量化耗时: {quant_time:.0f}s, 模型大小: {model_size_gb:.1f} GB")
if fp_medium and i4_medium:
    print(f"  FP16: {fp16_gb:.1f} GB, {fp_medium['tok_per_s']} tok/s")
    print(f"  INT4: {int4_gb:.1f} GB, {i4_medium['tok_per_s']} tok/s")
    print(f"  显存节省: {(1-int4_gb/fp16_gb)*100:.0f}%, "
          f"速度比: {i4_medium['tok_per_s']/fp_medium['tok_per_s']:.1f}x")

print(f"\n💡 复制结果文件到本地:")
print(f"   cat {RESULTS_FILE}")
