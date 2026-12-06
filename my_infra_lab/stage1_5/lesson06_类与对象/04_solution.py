"""
微课 1.6 练习参考答案（Solution）
请先独立完成 03_exercise.py 后再打开核对！
"""


# 题 1（预测输出）
class StepCounter:
    def __init__(self, start=0):
        self.count = start

    def inc(self, step=1):
        self.count += step
        return self.count


a = StepCounter()      # start 用默认值 0
b = StepCounter(5)     # start=5
a.inc(3)               # a.count 变成 3
b.inc()                # step 用默认值 1，b.count 变成 6

pred_a = 3
pred_b = 6
assert pred_a == a.count and pred_b == b.count


# 题 2（找错并改正）
class CounterCache:
    def __init__(self, limit):
        self.limit = limit   # 必须加上 self.
        self.count = 0       # 必须加上 self.

    def add(self, n):        # 第一参数必须补上 self
        self.count += n


cc = CounterCache(limit=10)
cc.add(4)
assert cc.limit == 10 and cc.count == 4


# 题 3（迁移到显存块管理器原型）
class BlockPool:
    def __init__(self, total_blocks):
        self.free_blocks = total_blocks

    def alloc(self, n):
        if self.free_blocks >= n:
            self.free_blocks -= n
            return True
        return False


pool = BlockPool(total_blocks=8)
assert pool.free_blocks == 8
assert pool.alloc(5) is True and pool.free_blocks == 3
assert pool.alloc(4) is False and pool.free_blocks == 3

print("04_solution.py 全部断言校验通过！")
