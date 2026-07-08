#!/usr/bin/env python3
"""
quantization-lab / gptq_quantize.py
Week 13 Day 5: AutoGPTQ 真正量化实验

对比三种 INT4 方案:
  1. bitsandbytes 动态量化 (加载时量化, 不保存)
  2. AutoGPTQ 量化 (校准数据+量化+保存, 从 ModelScope 下载基座模型)
  3. 加载已保存的 GPTQ 模型 + 推理

运行方式:
    # 完整流水线: 下载 → GPTQ 量化 → 保存 → 加载 → 对比
    python gptq_quantize.py --model Qwen/Qwen2.5-0.5B-Instruct

    # 7B 模型 (需要在 GPU ≥22GB 的环境)
    python gptq_quantize.py --model Qwen/Qwen2.5-7B-Instruct

    # 仅量化, 不对比
    python gptq_quantize.py --model Qwen/Qwen2.5-0.5B-Instruct --quantize-only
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
from modelscope import snapshot_download

# ═══════════════════════════════════════════════════════════════
# Part 1: GPTQ 量化函数
# ═══════════════════════════════════════════════════════════════

# C4 校准数据集（轻量版, 用 wikitext 的前 N 条）
CALIBRATION_TEXTS = [
    "The quick brown fox jumps over the lazy dog.",
    "Machine learning is a subset of artificial intelligence.",
    "Transformers have revolutionized natural language processing.",
    "Quantization reduces model size by using fewer bits per parameter.",
    "Large language models can generate coherent and fluent text.",
    "Attention mechanisms allow models to focus on relevant parts of input.",
    "Deep learning uses neural networks with many layers.",
    "PyTorch is an open source machine learning framework.",
    "Zero-shot learning means the model can perform tasks without training examples.",
    "Fine-tuning adapts a pre-trained model to a specific downstream task.",
    # 中文校准数据
    "人工智能正在改变我们与计算机交互的方式。",
    "量化技术可以显著减少模型的显存占用和推理时间。",
    "大语言模型通过预训练学习语言的内在规律。",
    "深度学习是机器学习的一个重要分支。",
    "神经网络由多个层级组成，每层提取不同层次的特征。",
    "自然语言处理是人工智能领域的重要研究方向。",
    "模型部署需要考虑推理速度和服务延迟。",
    "知识蒸馏可以将大模型的知识转移到小模型中。",
    "注意力机制是Transformer架构的核心组件。",
    "迁移学习利用预训练模型加速下游任务的学习过程。",
]


def get_calibration_dataset(tokenizer, texts=None, nsamples=128, seqlen=2048):
    """
    生成 GPTQ 校准数据集。
    由于没有真实数据集, 用少量文本重复填充。
    ModelScope Notebook 上可以用 datasets 加载 wikitext/c4。
    """
    from torch import LongTensor
    texts = texts or CALIBRATION_TEXTS

    # 编码所有文本
    all_ids = []
    for t in texts:
        ids = tokenizer.encode(t)
        all_ids.append(ids)

    # 拼接, 截取足够 token
    flattened = [i for ids in all_ids for i in ids]

    # 分组为 nsamples 个样本
    samples = []
    chunk_size = seqlen
    for i in range(nsamples):
        token_start = (i * chunk_size) % max(len(flattened) - chunk_size, 1)
        chunk = flattened[token_start:token_start + chunk_size]
        if len(chunk) < chunk_size:
            chunk = chunk + [tokenizer.pad_token_id or 0] * (chunk_size - len(chunk))
        samples.append(LongTensor([chunk]))

    print(f"   📊 校准数据集: {len(samples)} 样本 × {seqlen} tokens")
    return samples


def gptq_quantize_model(base_model_path, save_dir, bits=4, group_size=128):
    """
    用 AutoGPTQ 对模型做真正的 INT4 量化。

    参数:
        base_model_path: ModelScope 本地缓存的基座模型路径
        save_dir: 量化后模型保存路径
        bits: 量化位数 (4)
        group_size: GPTQ 分组大小 (128)
    """
    from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig

    print(f"\n{'='*60}")
    print(f"🔧 AutoGPTQ 量化 — {os.path.basename(base_model_path)}")
    print(f"{'='*60}")

    # 加载 tokenizer
    print("\n1️⃣  加载 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id or 0

    # 量化配置
    quant_config = BaseQuantizeConfig(
        bits=bits,
        group_size=group_size,
        damp_percent=0.01,
        desc_act=False,   # 不按激活值降序（节省显存）
        sym=True,         # 对称量化
        true_sequential=True,
    )

    print(f"   bits={bits}, group_size={group_size}, sym=True, desc_act=False")

    # 加载基座模型
    print("\n2️⃣  加载基座模型 (FP16)...")
    t0 = time.time()
    model = AutoGPTQForCausalLM.from_pretrained(
        base_model_path,
        quant_config,
        trust_remote_code=True,
        use_safetensors=True,
    )
    load_time = time.time() - t0
    print(f"   ⏱️  加载耗时: {load_time:.1f}s")

    # 准备校准数据
    print("\n3️⃣  准备校准数据...")
    calib_data = get_calibration_dataset(tokenizer)

    # 执行量化
    print("\n4️⃣  执行量化 (这一步最慢)...")
    t0 = time.time()
    model.quantize(calib_data, batch_size=1)
    quant_time = time.time() - t0
    print(f"   ⏱️  量化耗时: {quant_time:.1f}s")

    # 保存量化模型
    print(f"\n5️⃣  保存量化模型到 {save_dir}...")
    os.makedirs(save_dir, exist_ok=True)
    model.save_quantized(save_dir, use_safetensors=True)
    tokenizer.save_pretrained(save_dir)

    # 计算文件大小
    total_size = 0
    for dirpath, _, filenames in os.walk(save_dir):
        for f in filenames:
            total_size += os.path.getsize(os.path.join(dirpath, f))

    gb = total_size / (1024**3)

    print(f"\n   ✅ 量化完成!")
    print(f"   保存路径: {save_dir}")
    print(f"   模型文件大小: {gb:.2f} GB")
    print(f"   量化耗时: {quant_time:.1f}s")

    return {
        "base_model": base_model_path,
        "save_dir": save_dir,
        "bits": bits,
        "group_size": group_size,
        "file_size_gb": round(gb, 2),
        "load_time_s": round(load_time, 1),
        "quant_time_s": round(quant_time, 1),
    }


# ═══════════════════════════════════════════════════════════════
# Part 2: 加载 GPTQ 模型 + 推理
# ═══════════════════════════════════════════════════════════════

def load_and_infer_gptq_model(model_dir, prompts=None):
    """
    加载已保存的 GPTQ 量化模型并推理。
    """
    from auto_gptq import AutoGPTQForCausalLM

    print(f"\n{'='*60}")
    print(f"🚀 加载 GPTQ 量化模型推理")
    print(f"{'='*60}")

    t0 = time.time()
    model = AutoGPTQForCausalLM.from_quantized(
        model_dir,
        device_map="auto",
        trust_remote_code=True,
        use_safetensors=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    load_time = time.time() - t0

    # GPU 显存
    if torch.cuda.is_available():
        mem_used = torch.cuda.max_memory_allocated() / 1024**3
        torch.cuda.reset_peak_memory_stats()
    else:
        mem_used = 0

    print(f"   ⏱️  加载耗时: {load_time:.1f}s")
    print(f"   💾 显存占用: {mem_used:.1f} GB")

    prompts = prompts or ["请用一句话介绍北京。", "什么是机器学习？"]
    results = []

    for prompt in prompts:
        print(f"\n   📝 Prompt: {prompt}")
        inputs = tokenizer(prompt, return_tensors="pt")
        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}

        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=50,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        n_tokens = outputs.shape[1] - inputs["input_ids"].shape[1]
        tps = n_tokens / elapsed if elapsed > 0 else 0

        print(f"   📤 输出: {text[:100]}...")
        print(f"   ⚡ 速度: {tps:.1f} tok/s ({n_tokens} tokens, {elapsed:.2f}s)")

        results.append({
            "prompt": prompt,
            "output": text,
            "tokens": n_tokens,
            "time_s": round(elapsed, 2),
            "tok_per_s": round(tps, 1),
        })

    return {
        "load_time_s": round(load_time, 1),
        "gpu_memory_gb": round(mem_used, 1),
        "results": results,
    }


# ═══════════════════════════════════════════════════════════════
# Part 3: 对比汇总（bitsandbytes vs GPTQ）
# ═══════════════════════════════════════════════════════════════

def compare_bnb_vs_gptq(bnb_results_file=None, gptq_results=None):
    """
    对比 bitsandbytes 动态量化 和 GPTQ 静态量化的差异。
    """
    print(f"\n{'='*65}")
    print("📊 bitsandbytes vs GPTQ 量化对比")
    print(f"{'='*65}")

    print("""
    对比维度           | bitsandbytes              | AutoGPTQ
    ─────────────────────────────────────────────────────────────
    量化时机            | 加载时动态量化            | 离线静态量化
    需要校准数据        | ❌ 不需要                 | ✅ 需要校准数据
    量化耗时            | ~0 (加载时顺便做)          | 数分钟到数十分钟
    模型可保存          | ❌ 不保存，每次重新量化    | ✅ 保存为独立模型文件
    磁盘占用            | 等同于 FP16 基座          | ~1/4 (INT4)
    推理速度            | 较慢 (每层动态解量化)      | 更快 (直接 INT4 计算)
    显存占用            | 约 1/4                    | 约 1/4 + 分组参数
    适用场景            | 研究和快速测试            | 生产部署
    """)

    print(f"{'='*65}")
    print("🎯 核心区别一句话:")
    print('   bitsandbytes = 加载时"临时"量化，每次跑都要做')
    print('   GPTQ = 提前做好量化，保存为新模型，后续直接加载推理')
    print(f"{'='*65}")


# ═══════════════════════════════════════════════════════════════
# Part 4: 主程序
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Week 13 Day 5: AutoGPTQ 量化实验"
    )
    parser.add_argument(
        "--model", default="Qwen/Qwen2.5-0.5B-Instruct",
        help="ModelScope 模型 ID"
    )
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--save-dir", default=None)
    parser.add_argument("--quantize-only", action="store_true",
                        help="仅量化，不进行推理对比")
    parser.add_argument("--infer-only", action="store_true",
                        help="仅推理已量化的模型")
    parser.add_argument("--skip-quantize", action="store_true",
                        help="跳过量化，直接进入对比说明")

    args, _ = parser.parse_known_args()

    # 环境信息
    print(f"\nEnvironment:")
    print(f"  PyTorch: {torch.__version__}")
    print(f"  CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"  GPU: {props.name} ({props.total_memory / 1024**3:.1f} GB)")
    else:
        print(f"  ⚠️  CPU only! 量化实验需要在 GPU 环境运行")

    save_dir = args.save_dir or f"/tmp/gptq-quantized-{args.model.replace('/', '-')}"

    if args.skip_quantize or args.infer_only:
        if not args.infer_only:
            compare_bnb_vs_gptq()
        if os.path.isdir(save_dir):
            load_and_infer_gptq_model(save_dir)
        else:
            print(f"\n⚠️  量化模型不存在: {save_dir}")
            print("   请在有 GPU 的环境运行: python gptq_quantize.py")
        return

    if not torch.cuda.is_available():
        print(f"\n⚠️  当前无 GPU！仅展示代码逻辑和对比说明。")
        compare_bnb_vs_gptq()
        print(f"\n📋 在有 GPU 的环境执行量化:")
        print(f"   python gptq_quantize.py --model {args.model}")
        return

    # ── 开始量化 ──
    print(f"\n📦 下载模型: {args.model}")
    try:
        base_path = snapshot_download(args.model)
        print(f"   💾 缓存路径: {base_path}")
    except Exception as e:
        print(f"   ❌ 下载失败: {e}")
        print(f"   尝试使用本地缓存...")
        # 降级：直接传 model ID
        base_path = args.model

    # 执行量化
    quant_info = gptq_quantize_model(
        base_path,
        save_dir,
        bits=args.bits,
        group_size=args.group_size,
    )

    # 推理对比
    if not args.quantize_only:
        infer_info = load_and_infer_gptq_model(save_dir)

        # 保存结果
        result_file = os.path.join(save_dir, "quant_results.json")
        with open(result_file, "w", encoding="utf-8") as f:
            json.dump({
                "quant": quant_info,
                "infer": infer_info,
            }, f, ensure_ascii=False, indent=2)
        print(f"\n📄 结果已保存: {result_file}")

    # 对比说明
    compare_bnb_vs_gptq()

    print(f"\n✅ Day 5 完成！")


if __name__ == "__main__":
    main()
