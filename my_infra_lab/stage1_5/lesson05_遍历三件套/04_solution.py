"""
微课 1.5 练习参考答案（Solution）
请先独立完成 03_exercise.py 后再打开核对！
"""

# 题 1（预测输出）
a = [10, 20, 30]
b = ["x", "y"]
pred_1 = [(10, "x"), (20, "y")]  # zip 在较短的 b 结束时停止，30 被忽略
pred_2 = ["M2", "M1"]            # 按 mem (3 < 14) 升序排列

assert pred_1 == list(zip(a, b))

# 题 2（找错并改正）
indexed = [(i, v) for i, v in enumerate([100, 200])]
sorted_tasks = sorted([{"id": 1, "cost": 9}, {"id": 2, "cost": 4}], key=lambda t: t["cost"])

assert indexed == [(0, 100), (1, 200)]
assert sorted_tasks == [{"id": 2, "cost": 4}, {"id": 1, "cost": 9}]

# 题 3（迁移到推理对照与调度）
token_ids = [17177, 18538]
tokens = ["分", "页"]
queue = [{"req": "R1", "prompt": 500}, {"req": "R2", "prompt": 1200}, {"req": "R3", "prompt": 80}]

pairs = [f"{tid}:{tok}" for tid, tok in zip(token_ids, tokens)]
ordered_queue = sorted(queue, key=lambda q: q["prompt"], reverse=True)
priority_ids = [q["req"] for q in ordered_queue]

assert pairs == ["17177:分", "18538:页"]
assert priority_ids == ["R2", "R1", "R3"]

print("04_solution.py 全部断言校验通过！")
