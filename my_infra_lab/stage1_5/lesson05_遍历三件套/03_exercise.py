"""
微课 1.5 课后练习（Exercise）
请按顺序完成以下 3 题，填写 TODO 部分（完成后再与 04_solution.py 核对）。
"""

# =====================================================================
# 题 1（A 类 - 预测输出）【1 题示范 + 2 道待预测】
# =====================================================================
a = [10, 20, 30]
b = ["x", "y"]

# [示范] list(enumerate(b)) -> [(0, "x"), (1, "y")]
pred_example = [(0, "x"), (1, "y")]
assert list(enumerate(b)) == pred_example, "示范校验失败"

# TODO 1.1：预测 list(zip(a, b)) 的结果（提示：a 有 3 个，b 只有 2 个，把 [] 改成你的预测列表）
pred_1 = [(10, "x"), (20, "y")]

# TODO 1.2：预测 [item["name"] for item in sorted([{"name": "M1", "mem": 14}, {"name": "M2", "mem": 3}], key=lambda m: m["mem"])]
pred_2 = ["M2", "M1"]   # 默认按 mem 升序排列


# =====================================================================
# 题 2（B 类 - 找错并改正）【带关键提示】
# 提示：下面想做两件事，但原写法各有 1 个报错：
#       1) 遍历 nums 时想拿编号和数字，却忘了套 enumerate()；
#       2) 给字典列表排序时忘了写 key=lambda ...，导致 TypeError。
# =====================================================================
# 错误原代码参考：
#   indexed = [(i, v) for i, v in [100, 200]]
#   sorted_tasks = sorted([{"id": 1, "cost": 9}, {"id": 2, "cost": 4}])

# TODO 2：修复下面两行代码，使 indexed == [(0, 100), (1, 200)]，且 sorted_tasks 按 "cost" 从小到大排好
indexed = [(i, v) for i, v in enumerate([100, 200])]
sorted_tasks = sorted([{"id": 1, "cost": 9}, {"id": 2, "cost": 4}], key=lambda t: t["cost"])


# =====================================================================
# 题 3（C 类 - 迁移到推理对照与调度）【独立完成】
# 场景：
#   1. 给定 token_ids = [17177, 18538] 和 tokens = ["分", "页"]，
#      请用 zip() 与列表推导式生成配对字符串列表，格式为 ["17177:分", "18538:页"]，赋值给 pairs。
#   2. 给定并发排队请求 queue = [{"req": "R1", "prompt": 500}, {"req": "R2", "prompt": 1200}, {"req": "R3", "prompt": 80}]，
#      请用 sorted(..., reverse=True) 按 "prompt" 从大到小排序，并提取排好序的 "req" 名字列表，赋值给 priority_ids。
# =====================================================================
token_ids = [17177, 18538]
tokens = ["分", "页"]
queue = [{"req": "R1", "prompt": 500}, {"req": "R2", "prompt": 1200}, {"req": "R3", "prompt": 80}]

# TODO 3：填写下面两行
pairs = [f"{tid}:{token}" for tid, token in zip(token_ids, tokens)]
priority_ids = [item["req"] for item in sorted(queue, key=lambda r: r["prompt"], reverse=True)]


# =====================================================================
# 自动自检区（全部填写完毕后直接运行本文件即可检验）
# =====================================================================
if __name__ == "__main__":
    assert pred_1 == [(10, "x"), (20, "y")], f"题 1.1 预测有误，实际为 {list(zip(a, b))}"
    assert pred_2 == ["M2", "M1"], "题 1.2 预测有误，实际应为 ['M2', 'M1']"
    assert indexed == [(0, 100), (1, 200)], f"题 2 indexed 不符: {indexed}"
    assert sorted_tasks == [{"id": 2, "cost": 4}, {"id": 1, "cost": 9}], f"题 2 sorted_tasks 不符: {sorted_tasks}"
    assert pairs == ["17177:分", "18538:页"], f"题 3 pairs 不符: {pairs}"
    assert priority_ids == ["R2", "R1", "R3"], f"题 3 priority_ids 不符: {priority_ids}"
    print("恭喜！微课 1.5 全部 3 道练习自检通过！")
