"""
微课 1.2 课后练习（Exercise）
请按顺序完成以下 3 题，填写 TODO 部分（完成后再与 04_solution.py 核对）。
"""

# =====================================================================
# 题 1（A 类 - 预测输出）【1 题示范 + 2 道待预测】
# =====================================================================
d = {"layers": 28, "heads": 12}

# [示范] d["layers"] 存在，直接取出 28
pred_example = 28
assert d["layers"] == pred_example, "示范校验失败"

# TODO 1.1：预测 d.get("kv_heads", 2) 的返回值（把 None 改成你的预测数字）
pred_1 = 2# 不存在，返回默认值 2

# TODO 1.2：预测 d.get("rope_theta") 的返回值（提示：没传第二个参数，把 "placeholder" 改成你的预测）
pred_2 = None# 不存在


# =====================================================================
# 题 2（B 类 - 找错并改正）【带关键提示】
# 提示：下面想从 config 字典读取可选字段 "sliding_window"，如果没写就默认用 None，
#       但原代码直接用了方括号取值，导致运行必报 KeyError！
# 原错误写法：
#   window = model_cfg["sliding_window"]
# =====================================================================
model_cfg = {"hidden_size": 1536, "use_sliding_window": False}

# TODO 2：用 .get() 修复下面这行，使程序不报错且 window 得到默认值 None
window = model_cfg.get("sliding_window")# 默认 None


# =====================================================================
# 题 3（C 类 - 迁移到推理配置）【独立完成】
# 场景：模拟 Qwen2 配置字典 qwen_cfg。
# 要求：
#   1. 安全读取 "head_dim"；若字典里没有，则用 hidden_size // num_attention_heads 计算（赋值给 head_dim）
#   2. 判断 "use_cache" 是否存在于 qwen_cfg 的键中（赋值布尔值给 has_cache_flag）
#   3. 向 qwen_cfg 中新增一条键值对："dtype": "bfloat16"
# =====================================================================
qwen_cfg = {
    "hidden_size": 1536,
    "num_attention_heads": 12,
    "num_key_value_heads": 2,
}

# TODO 3：填写下面三处操作
head_dim = qwen_cfg.get("head_dim", qwen_cfg["hidden_size"] // qwen_cfg["num_attention_heads"])
has_cache_flag = "use_cache" in qwen_cfg# 表达式判断
# (在这里写一行代码，给 qwen_cfg 新增 "dtype": "bfloat16")
qwen_cfg["dtype"] = "bfloat16"


# =====================================================================
# 自动自检区（全部填写完毕后直接运行本文件即可检验）
# =====================================================================
if __name__ == "__main__":
    assert pred_1 == d.get("kv_heads", 2), f"题 1.1 预测有误，实际为 {d.get('kv_heads', 2)}"
    assert pred_2 is None, f"题 1.2 预测有误，实际为 {d.get('rope_theta')}"
    assert window is None, f"题 2 应返回 None，当前为 {window}"
    assert head_dim == 128, f"题 3 head_dim 应为 128，当前为 {head_dim}"
    assert has_cache_flag is False, f"题 3 has_cache_flag 应为 False，当前为 {has_cache_flag}"
    assert qwen_cfg.get("dtype") == "bfloat16", "题 3 未成功新增 'dtype': 'bfloat16'"
    print("恭喜！微课 1.2 全部 3 道练习自检通过！")
