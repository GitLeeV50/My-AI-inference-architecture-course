"""
微课 1.8 综合练习参考答案（Solution）
请先独立完成 03_exercise.py 后再打开核对！
"""

# 题 1（综合预测输出）
batch = [
    {"name": "A", "in_len": 4, "out": [1, 2, 3, 4, 10, 20, 151645]},
    {"name": "B", "in_len": 2, "out": [8, 9, 30, 151645]},
]
pred_names = ["B", "A"]  # B 的 in_len=2 < A 的 in_len=4
pred_total_gen = 3       # A 切出 [10, 20] (2个) + B 切出 [30] (1个) = 3

assert pred_names == [item["name"] for item in sorted(batch, key=lambda x: x["in_len"])]
assert pred_total_gen == sum(len(item["out"][item["in_len"]:-1]) for item in batch)


# 题 2（综合排错并改正）
class MiniSession:
    def __init__(self, eos_id=151645, **kwargs):
        self.eos_id = eos_id
        self.cleared = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.cleared = True


test_cfg = {"eos_id": 999, "tag": "test"}
with MiniSession(**test_cfg) as s:
    assert s is not None and s.eos_id == 999
assert s.cleared is True


# 题 3（独立手写迷你批处理流水线）
def process_batch(reqs, cfg):
    eos_id = cfg.get("eos_id", 151645)
    ordered = sorted(reqs, key=lambda r: r["in_len"])
    replies = [
        r["tokens"][r["in_len"]:-1] if r["tokens"][-1] == eos_id else r["tokens"][r["in_len"]:]
        for r in ordered
    ]
    return {
        "order": [r["id"] for r in ordered],
        "replies": replies,
        "total_tokens": sum(len(rep) for rep in replies),
    }


sample_reqs = [
    {"id": "Q1", "in_len": 3, "tokens": [1, 2, 3, 50, 60, 151645]},
    {"id": "Q2", "in_len": 1, "tokens": [9, 70, 80, 90]},
]
res = process_batch(sample_reqs, cfg={})
assert res == {
    "order": ["Q2", "Q1"],
    "replies": [[70, 80, 90], [50, 60]],
    "total_tokens": 5,
}

print("04_solution.py 全部断言校验通过！")
