"""
微课 1.3 课后练习（Exercise）
请按顺序完成以下 3 题，填写 TODO 部分（完成后再与 04_solution.py 核对）。
"""

# =====================================================================
# 题 1（A 类 - 预测输出）【1 题示范 + 2 道待预测】
# =====================================================================
def calc_kv(layers, kv_heads=2, head_dim=128):
    return layers * kv_heads * head_dim


# [示范] 只传位置参数 28，其余使用默认值 kv_heads=2, head_dim=128 -> 28 * 2 * 128 = 7168
pred_example = 7168
assert calc_kv(28) == pred_example, "示范校验失败"

# TODO 1.1：预测 calc_kv(10, head_dim=64) 的返回值（把 None 改成你的预测数字）
pred_1 = 1280# 10 * 2 * 64 = 1280

# TODO 1.2：使用关键字解包调用，预测 calc_kv(**{"layers": 4, "kv_heads": 4, "head_dim": 10}) 的返回值
pred_2 = 160# **拆包


# =====================================================================
# 题 2（B 类 - 找错并改正）【带关键提示】
# 提示：下面想用 **req 字典解包调用 run_step()，但目前运行会连续踩到本课讲的两个坑：
#       1) 字典里的 "max_new_tokens" 和外面传的 max_new_tokens 撞车（multiple values）
#       2) 字典里多出了函数不认识的 "attention_mask"（unexpected keyword argument）
# 请通过修改函数定义（加 **kwargs）和调用传参（去掉重复参数）修复这段代码！
# =====================================================================
def run_step(input_ids, max_new_tokens=64, **kwargs):   # TODO 2.1：在这里加上 **kwargs 接收多余字段
    return len(input_ids) + max_new_tokens


req = {"input_ids": [10, 20, 30], "attention_mask": [1, 1, 1], "max_new_tokens": 16}

# TODO 2.2：修改下面这行调用，消除参数重复冲突，使结果为 3 + 16 = 19
# 错误原代码：res_2 = run_step(**req, max_new_tokens=32)
res_2 = run_step(**req)# 参数不得重复，去掉 显式传递的 max_new_tokens=32


# =====================================================================
# 题 3（C 类 - 迁移到推理调用）【独立完成】
# 场景：自己动手写一个模拟推理函数 run_infer，并用字典解包调用它。
# 要求：
#   1. 定义函数 run_infer(input_ids, max_new_tokens=64, do_sample=False)
#      返回一个字典：{"len": len(input_ids), "max_new": max_new_tokens, "sample": do_sample}
#   2. 给定请求字典 infer_req = {"input_ids": [101, 102, 103, 104]}
#      请用 **infer_req 解包调用 run_infer，并将结果赋值给 result_3（保留其余两个默认值）
# =====================================================================
infer_req = {"input_ids": [101, 102, 103, 104]}

# TODO 3：定义 run_infer 并用 **infer_req 调用赋值给 result_3
def run_infer(input_ids, max_new_tokens=64, do_sample=False, **kwargs):
    return {"len": len(input_ids), "max_new": max_new_tokens, "sample": do_sample}
result_3 = run_infer(**infer_req)


# =====================================================================
# 自动自检区（全部填写完毕后直接运行本文件即可检验）
# =====================================================================
if __name__ == "__main__":
    assert pred_1 == calc_kv(10, head_dim=64), f"题 1.1 预测有误，实际为 {calc_kv(10, head_dim=64)}"
    assert pred_2 == 160, f"题 1.2 预测有误，实际应为 160"
    assert res_2 == 19, f"题 2 res_2 应为 19，当前为 {res_2}"
    assert result_3 == {"len": 4, "max_new": 64, "sample": False}, f"题 3 结果不符: {result_3}"
    print("恭喜！微课 1.3 全部 3 道练习自检通过！")
