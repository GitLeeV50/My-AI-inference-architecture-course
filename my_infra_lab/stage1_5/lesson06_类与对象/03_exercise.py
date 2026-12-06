"""
微课 1.6 课后练习（Exercise）
请按顺序完成以下 3 题，填写 TODO 部分（完成后再与 04_solution.py 核对）。
"""


# =====================================================================
# 题 1（A 类 - 预测输出）【1 题示范 + 2 道待预测】
# =====================================================================
class StepCounter:
    def __init__(self, start=0):
        self.count = start

    def inc(self, step=1):
        self.count += step
        return self.count


# [示范] s0 = StepCounter(10) -> s0.inc(2) 返回 12
s0 = StepCounter(10)
pred_example = 12
assert s0.inc(2) == pred_example, "示范校验失败"

# TODO 1.1：下面新建两个独立对象 a 和 b，请预测 a.count 和 b.count 的值
a = StepCounter()
b = StepCounter(5)
a.inc(3)
b.inc()
pred_a = 3    # 填入你预测的 a.count
pred_b = 6    # 填入你预测的 b.count


# =====================================================================
# 题 2（B 类 - 找错并改正）【带关键提示】
# 提示：下面这个 CounterCache 类藏着 2 个经典 bug：
#       1) __init__ 里忘了写 self. 导致 count 属性丢失 (AttributeError)
#       2) add 方法参数表里忘了在第一位写 self (TypeError)
# 请直接修改下面的 CounterCache 类定义，让自检代码顺利跑通！
# =====================================================================
class CounterCache:
    def __init__(self, limit):
        # TODO 2.1：修复下面两行（确保 limit 和 count 都绑在 self 上）
        self.limit = limit
        self.count = 0

    # TODO 2.2：修复下面方法的参数列表（补上 self）与方法体
    def add(self, n):
        self.count += n


# =====================================================================
# 题 3（C 类 - 迁移到显存块管理器原型）【独立完成】
# 场景：在未来的 PagedAttention 显存管理器中，我们需要一个 BlockPool 类。
# 要求：编写一个名为 BlockPool 的类：
#   1. __init__(self, total_blocks)：保存属性 self.free_blocks = total_blocks
#   2. alloc(self, n)：如果 self.free_blocks >= n，就扣减 self.free_blocks -= n 并返回 True；
#                      否则不扣减，直接返回 False。
# =====================================================================
# TODO 3：在这里从零定义 BlockPool 类
class BlockPool:
    def __init__(self, total_blocks):
        self.free_blocks = total_blocks

    def alloc(self, n):
        if self.free_blocks >= n:
            self.free_blocks -= n
            return True
        else:
            return False


# =====================================================================
# 自动自检区（全部填写完毕后直接运行本文件即可检验）
# =====================================================================
if __name__ == "__main__":
    assert pred_a == a.count, f"题 1 a.count 预测有误，实际为 {a.count}"
    assert pred_b == b.count, f"题 1 b.count 预测有误，实际为 {b.count}"

    cc = CounterCache(limit=10)
    cc.add(4)
    assert cc.limit == 10 and cc.count == 4, "题 2 CounterCache 修复未达预期"

    pool = BlockPool(total_blocks=8)
    assert pool.free_blocks == 8, "题 3 初始化 free_blocks 应为 8"
    assert pool.alloc(5) is True and pool.free_blocks == 3, "题 3 alloc(5) 应成功且剩余 3"
    assert pool.alloc(4) is False and pool.free_blocks == 3, "题 3 alloc(4) 应失败且剩余仍为 3"
    print("恭喜！微课 1.6 全部 3 道练习自检通过！")
