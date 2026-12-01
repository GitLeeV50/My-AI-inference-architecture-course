"""
微课 1.3 练习参考答案（Solution）
请先独立完成 03_exercise.py 后再打开核对！
"""


# 题 1（预测输出）
def calc_kv(layers, kv_heads=2, head_dim=128):
    return layers * kv_heads * head_dim


pred_1 = 1280  # 10 * 2(默认值) * 64 = 1280
pred_2 = 160   # 4 * 4 * 10 = 160

assert pred_1 == calc_kv(10, head_dim=64)
assert pred_2 == calc_kv(**{"layers": 4, "kv_heads": 4, "head_dim": 10})


# 题 2（找错并改正）
def run_step(input_ids, max_new_tokens=64, **kwargs):  # 加上 **kwargs 收下多余的 attention_mask
    return len(input_ids) + max_new_tokens


req = {"input_ids": [10, 20, 30], "attention_mask": [1, 1, 1], "max_new_tokens": 16}
res_2 = run_step(**req)  # 去掉外面重复的 max_new_tokens=32

assert res_2 == 19


# 题 3（迁移到推理调用）
def run_infer(input_ids, max_new_tokens=64, do_sample=False):
    return {"len": len(input_ids), "max_new": max_new_tokens, "sample": do_sample}


infer_req = {"input_ids": [101, 102, 103, 104]}
result_3 = run_infer(**infer_req)

assert result_3 == {"len": 4, "max_new": 64, "sample": False}
print("04_solution.py 全部断言校验通过！")
