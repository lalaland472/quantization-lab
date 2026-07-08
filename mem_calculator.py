"""
quantization-lab / mem_calculator.py
Week 13 Day 4: 显存计算器 — 不用跑模型就能算出节省量

对应 Day 1 的显存表，这是一个自动化版本
"""

def calculate_memory(model_billion_params: float, quant_bits: int, group_size: int = 128):
    """
    计算量化后的模型显存占用

    参数:
        model_billion_params: 模型参数量（十亿），如 7 代表 7B
        quant_bits: 量化位数，如 4 代表 INT4
        group_size: 量化分组大小（GPTQ 的 group size），默认 128

    返回:
        dict: 包含各种精度下的显存对比
    """
    n = model_billion_params * 1e9

    # 权重显存
    weight_bytes = n * quant_bits / 8

    # scale 参数显存（group_size 相关 — 对应 Day 2 的 group size）
    n_groups = n / group_size
    scale_bytes = n_groups * 4  # scale 用 FP32（4 字节）

    # zero point 参数
    zp_bytes = n_groups * 4  # zero point 也用 FP32

    total_weights = weight_bytes + scale_bytes + zp_bytes
    effective_bits = total_weights / n * 8

    # 比较：全精度
    fp16_total = n * 2
    fp32_total = n * 4

    return {
        "params_billion": model_billion_params,
        "quant_bits": quant_bits,
        "group_size": group_size,
        "weight_gb": round(weight_bytes / 1e9, 2),
        "scale_gb": round(scale_bytes / 1e9, 3),
        "zp_gb": round(zp_bytes / 1e9, 3),
        "total_gb": round(total_weights / 1e9, 2),
        "effective_bits": round(effective_bits, 2),
        "fp16_gb": round(fp16_total / 1e9, 2),
        "fp32_gb": round(fp32_total / 1e9, 2),
        "saving_vs_fp16": round((1 - total_weights / fp16_total) * 100, 1),
        "saving_vs_fp32": round((1 - total_weights / fp32_total) * 100, 1),
    }


def print_table(models: list, bits: list):
    """
    打印多模型多精度的显存对比表
    """
    print(f"\n{'='*65}")
    print("📊 模型量化显存计算器")
    print(f"{'='*65}")
    print(f"{'模型':<12} ", end="")
    for b in bits:
        label = f"INT{b}"
        print(f"{label:<8} ", end="")
    print("FP16      FP32     最佳节省")
    print(f"{'-'*65}")

    for m in models:
        print(f"{m['name']:<12} ", end="")
        best_saving = 0
        fp16_val = None
        fp32_val = None
        values = []
        for b in bits:
            r = calculate_memory(m["params"], b)
            values.append(r)
            fp16_val = r["fp16_gb"]
            fp32_val = r["fp32_gb"]
            best_saving = max(best_saving, r["saving_vs_fp16"])
            print(f"{r['total_gb']:.1f}GB    ", end="")
        print(f"{fp16_val:.1f}GB     {fp32_val:.1f}GB     {best_saving:.0f}%")

    print(f"{'='*65}")

    # 详细说明一例
    print("\n📝 详细示例 — Qwen2.5-7B INT4 (group_size=128):")
    r = calculate_memory(7, 4, 128)
    print(f"   权重: 7B × 4 bits / 8 = {r['weight_gb']} GB")
    print(f"   scale: 7B / 128 组 × 4 bytes = {r['scale_gb']} GB ({(r['scale_gb']/r['total_gb']*100):.1f}%)")
    print(f"   zero point: 7B / 128 组 × 4 bytes = {r['zp_gb']} GB")
    print(f"   总计: {r['total_gb']} GB (有效 {r['effective_bits']} bits/参数)")
    print(f"   对比 FP16 ({r['fp16_gb']} GB): 节省 {r['saving_vs_fp16']}%")


if __name__ == "__main__":
    models = [
        {"name": "Qwen2.5-0.5B", "params": 0.5},
        {"name": "Qwen2.5-1.5B", "params": 1.5},
        {"name": "Qwen2.5-7B", "params": 7},
        {"name": "Qwen2.5-14B", "params": 14},
    ]
    bits = [8, 4, 3]
    print_table(models, bits)

    # 额外：group size 的影响
    print("\n\n📝 Group Size 对显存的影响 — Qwen2.5-7B INT4:")
    for gs in [32, 64, 128, 256, 512]:
        r = calculate_memory(7, 4, gs)
        print(f"   group={gs:>4}: {r['total_gb']:.1f} GB, 有效 {r['effective_bits']} bits, scale占 {r['scale_gb']/r['total_gb']*100:.1f}%")
