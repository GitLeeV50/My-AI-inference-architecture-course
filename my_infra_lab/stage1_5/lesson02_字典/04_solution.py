"""
微课 1.2 练习参考答案（Solution）
请先独立完成 03_exercise.py 后再打开核对！
"""

# 题 1（预测输出）
d = {"layers": 28, "heads": 12}
pred_1 = 2       # "kv_heads" 不在字典里，返回指定的默认值 2
pred_2 = None    # "rope_theta" 不在字典里且没传默认值，返回 None

assert pred_1 == d.get("kv_heads", 2)
assert pred_2 is None

# 题 2（找错并改正）
model_cfg = {"hidden_size": 1536, "use_sliding_window": False}
window = model_cfg.get("sliding_window")   # 或写 model_cfg.get("sliding_window", None)

assert window is None

# 题 3（迁移到推理配置）
qwen_cfg = {
    "hidden_size": 1536,
    "num_attention_heads": 12,
    "num_key_value_heads": 2,
}

head_dim = qwen_cfg.get(
    "head_dim", qwen_cfg["hidden_size"] // qwen_cfg["num_attention_heads"]
)
has_cache_flag = "use_cache" in qwen_cfg
qwen_cfg["dtype"] = "bfloat16"

assert head_dim == 128
assert has_cache_flag is False
assert qwen_cfg["dtype"] == "bfloat16"

print("04_solution.py 全部断言校验通过！")
