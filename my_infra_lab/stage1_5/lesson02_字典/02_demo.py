"""
微课 1.2 演示脚本（Demo）
操作要求：
1. 先不要运行！先在纸上写出下面 5 个 print 会输出什么。
2. 写完后再运行脚本，核对你的预测。
"""

cfg = {"hidden_size": 1536, "num_attention_heads": 12}

print("隐藏维度:", cfg["hidden_size"])
print("默认层数:", cfg.get("num_hidden_layers", 28))
print("缺失字段:", cfg.get("sliding_window"))
print("尝试修改:", cfg.get("hidden_size", 512))
print("是否有head_dim:", "head_dim" in cfg)

cfg["head_dim"] = cfg["hidden_size"] // cfg["num_attention_heads"]
print("更新后head_dim:", cfg["head_dim"])
