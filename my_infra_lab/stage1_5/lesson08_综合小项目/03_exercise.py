"""
微课 1.8 综合练习（Python 篇结业战）
请按顺序完成以下 3 题，填写 TODO 部分（完成后再与 04_solution.py 核对）。
"""


# =====================================================================
# 题 1（A 类 - 综合预测输出）
# 请追踪下面代码（整合了 sorted + 切片 + 生成器求和），填写预测结果：
# =====================================================================
batch = [
    {"name": "A", "in_len": 4, "out": [1, 2, 3, 4, 10, 20, 151645]},
    {"name": "B", "in_len": 2, "out": [8, 9, 30, 151645]},
]
sorted_names = [item["name"] for item in sorted(batch, key=lambda x: x["in_len"])]
total_gen = sum(len(item["out"][item["in_len"]:-1]) for item in batch)
# TODO 1：把下面两个占位符改成你的预测结果
pred_names = ["B", "A"]       # 例如 ["A", "B"]
pred_total_gen = 3 # 一个整数


# =====================================================================
# 题 2（B 类 - 综合排错并改正）【带提示】
# 提示：下面这个 MiniSession 类和调用代码藏着 3 个之前学过的经典坑：
#       1) __init__ 没接收字典里多余的 "tag" 字段（缺 **kwargs）；
#       2) __enter__ 忘了 return self，导致 "as s" 拿到 None；
#       3) __exit__ 少了 3 个异常形参。
# 请直接修复 MiniSession 类定义，使下面 with 块和断言跑通！
# =====================================================================
class MiniSession:
    # TODO 2.1：补上 **kwargs 接收多余参数
    def __init__(self, eos_id=151645, **kwargs):    # kwargs 用于接收多余的 "tag" 字段
        self.eos_id = eos_id
        self.cleared = False

    # TODO 2.2：补上 return self
    def __enter__(self):
        return self # 必须返回 self

    # TODO 2.3：补全 __exit__ 的 3 个异常形参
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.cleared = True


# =====================================================================
# 题 3（C 类 - 独立手写迷你批处理流水线）
# 要求：编写函数 process_batch(reqs, cfg)，串联 1.1~1.5：
#   1. 从 cfg 中安全读取 "eos_id"，缺失时默认使用 151645；
#   2. 将 reqs 按 "in_len" 从小到大排序；
#   3. 对排好序的每条请求，切出纯回答：
#      - 如果 tokens[-1] == eos_id，切 tokens[in_len:-1]
#      - 否则切 tokens[in_len:]
#   4. 返回一个字典：
#      {
#          "order": [排好序的请求 "id" 列表],
#          "replies": [每条切出的纯回答列表],
#          "total_tokens": 所有纯回答的总 Token 数（用 sum(...) 算出）
#      }
# =====================================================================
def process_batch(reqs, cfg):
    # TODO 3：在这里实现函数体并返回结果字典
    eos_id = cfg.get("eos_id", 151645)  # 安全读取 eos_id，缺失时默认使用 151645
    ordered_reqs = sorted(reqs, key=lambda r: r["in_len"])
    replies = []
    for r in ordered_reqs:
        in_len = r["in_len"]
        tokens = r["tokens"]
        reply = tokens[in_len:-1] if tokens[-1] == eos_id else tokens[in_len:]
        replies.append(reply)
    return {"order": [r["id"] for r in ordered_reqs], "replies": replies, "total_tokens": sum(len(rep) for rep in replies)}


# =====================================================================
# 自动自检区（全部填写完毕后直接运行本文件即可检验）
# =====================================================================
if __name__ == "__main__":
    assert pred_names == sorted_names, f"题 1 pred_names 有误，实际为 {sorted_names}"
    assert pred_total_gen == total_gen, f"题 1 pred_total_gen 有误，实际为 {total_gen}"

    test_cfg = {"eos_id": 999, "tag": "test"}
    with MiniSession(**test_cfg) as s:
        assert s is not None and s.eos_id == 999, "题 2 进入 with 后 s.eos_id 应为 999"
    assert s.cleared is True, "题 2 离开 with 后 s.cleared 应自动变成 True"

    sample_reqs = [
        {"id": "Q1", "in_len": 3, "tokens": [1, 2, 3, 50, 60, 151645]},
        {"id": "Q2", "in_len": 1, "tokens": [9, 70, 80, 90]},  # 注意：末尾没有 151645！
    ]
    res = process_batch(sample_reqs, cfg={})  # 空字典测试默认 eos_id=151645
    assert res == {
        "order": ["Q2", "Q1"],
        "replies": [[70, 80, 90], [50, 60]],
        "total_tokens": 5,
    }, f"题 3 返回值不符: {res}"
    print("恭喜！微课 1.8（Python 篇结业项目）全部通过！")
