"""
实验 1.2：下载并解剖你的第一台实验靶机 —— Qwen2.5-1.5B-Instruct
目标：
1. 使用 ModelScope 将 Qwen/Qwen2.5-1.5B-Instruct 高速下载到 E 盘实验缓存目录。
2. 解析真实的 config.json，将第零章学到的层数、KV 头数（GQA）、维度公式落地。
3. 将模型以 BF16 精度加载进 RTX 5060 Ti 显存，核对“理论参数显存”与“实测显存增量”，并观察 GQA 权重形状差异。
"""

import json
import os
import torch
from modelscope import snapshot_download
from transformers import AutoModelForCausalLM

CACHE_DIR = r"e:\Python\PycharmProjects\self-llm\my_infra_lab\models_cache"
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"


def print_header(title: str) -> None:
    print("\n" + "=" * 70)
    print(f" {title}")
    print("=" * 70)


def step_1_download_model() -> str:
    """Part 1: 下载模型到本地 E 盘实验缓存目录（已存在时会自动复用缓存）"""
    print_header("步骤一：通过 ModelScope 下载 / 定位本地模型")
    os.makedirs(CACHE_DIR, exist_ok=True)
    model_dir = snapshot_download(MODEL_ID, cache_dir=CACHE_DIR)
    print(f"模型标识 : {MODEL_ID}")
    print(f"本地路径 : {model_dir}")
    return model_dir


def step_2_inspect_config(model_dir: str) -> dict:
    """Part 2: 解剖真实 config.json 并推算单个 Token 的 KV Cache 成本"""
    print_header("步骤二：解剖 config.json 与推导 KV Cache 单字显存成本")
    config_path = os.path.join(model_dir, "config.json")
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    layers = cfg["num_hidden_layers"]
    hidden_size = cfg["hidden_size"]
    q_heads = cfg["num_attention_heads"]
    kv_heads = cfg["num_key_value_heads"]
    head_dim = cfg.get("head_dim", hidden_size // q_heads)
    vocab_size = cfg["vocab_size"]
    max_pos = cfg["max_position_embeddings"]
    gqa_ratio = q_heads // kv_heads

    print(f"模型架构 (architectures)       : {cfg.get('architectures')}")
    print(f"默认精度 (torch_dtype)         : {cfg.get('torch_dtype', cfg.get('dtype'))}")
    print(f"词表大小 (vocab_size)          : {vocab_size:,}")
    print(f"隐藏层维度 (hidden_size)       : {hidden_size}")
    print(f"Transformer 层数 (layers)      : {layers}")
    print(f"Query 头数 (num_attention_heads): {q_heads}")
    print(f"KV 头数 (num_key_value_heads)  : {kv_heads}  (GQA 压缩比: {gqa_ratio}:1 !)")
    print(f"单头维度 (head_dim)            : {head_dim}")
    print(f"最大位置长度 (max_position)    : {max_pos:,} tokens")

    # 套用第零章 KV Cache 公式（BF16 下每个数字占 2 Bytes，乘以 2 代表 K 和 V 两份）
    kv_bytes_per_token = 2 * layers * kv_heads * head_dim * 2
    kv_kb_per_token = kv_bytes_per_token / 1024
    kv_mb_1k = (kv_bytes_per_token * 1000) / (1024**2)
    kv_mb_10k = (kv_bytes_per_token * 10000) / (1024**2)

    print("\n[KV Cache 成本推演 (BF16)]")
    print(f"  公式: 2(K/V) * {layers}(层) * {kv_heads}(KV头) * {head_dim}(头维) * 2(Bytes)")
    print(f"  每生成 1 个 Token 消耗 KV 显存 : {kv_bytes_per_token:,} Bytes ({kv_kb_per_token:.2f} KB)")
    print(f"  上下文 1,000 Tokens 消耗      : {kv_mb_1k:.2f} MB")
    print(f"  上下文 10,000 Tokens 消耗     : {kv_mb_10k:.2f} MB")

    return cfg


def step_3_load_and_verify_vram(model_dir: str) -> None:
    """Part 3: 将模型加载进 RTX 5060 Ti 显存并核对静态权重“房租”"""
    print_header("步骤三：加载进 GPU 显存并核对静态权重“房租”")

    torch.cuda.empty_cache()
    before_bytes = torch.cuda.memory_allocated()

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            dtype=torch.bfloat16,
            device_map="cuda",
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            torch_dtype=torch.bfloat16,
            device_map="cuda",
        )

    after_bytes = torch.cuda.memory_allocated()
    actual_bytes = after_bytes - before_bytes

    total_params = sum(p.numel() for p in model.parameters())
    theory_bytes = sum(p.numel() * p.element_size() for p in model.parameters())

    print(f"模型总参数量 (Parameters)  : {total_params:,} ({total_params / 1e9:.3f} B)")
    print(
        f"理论权重显存 (Theory VRAM) : {theory_bytes / (1024**2):.2f} MB "
        f"({theory_bytes / (1024**3):.3f} GB)"
    )
    print(
        f"显卡实测增量 (Actual VRAM) : {actual_bytes / (1024**2):.2f} MB "
        f"({actual_bytes / (1024**3):.3f} GB)"
    )
    print(f"理论与实测差额             : {(actual_bytes - theory_bytes) / (1024**2):.2f} MB")

    # 抽样打印代表性权重层，直观看到 GQA 下 k_proj / v_proj 比 q_proj 小得多
    print("\n[代表性权重层透视 (亲眼验证 GQA 结构差异)]")
    target_names = (
        "model.embed_tokens.weight",
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.k_proj.weight",
        "model.layers.0.self_attn.v_proj.weight",
        "model.layers.0.mlp.gate_proj.weight",
    )
    param_dict = dict(model.named_parameters())
    for name in target_names:
        if name in param_dict:
            p = param_dict[name]
            size_mb = (p.numel() * p.element_size()) / (1024**2)
            print(
                f"  - {name:42s} | shape={str(tuple(p.shape)):16s} | "
                f"dtype={str(p.dtype):14s} | {size_mb:6.2f} MB"
            )

    del model
    torch.cuda.empty_cache()


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("未检测到可用 CUDA GPU，请检查 ai-infra 环境与显卡驱动！")

    print(f"当前运行设备: {torch.cuda.get_device_name(0)}")
    model_dir = step_1_download_model()
    step_2_inspect_config(model_dir)
    step_3_load_and_verify_vram(model_dir)


if __name__ == "__main__":
    main()
