"""
微课 1.7 练习参考答案（Solution）
请先独立完成 03_exercise.py 后再打开核对！
"""


# 题 1（预测输出）
class LogScope:
    def __init__(self, log_list):
        self.log = log_list

    def __enter__(self):
        self.log.append("enter")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.log.append("exit")


err_logs = []
try:
    with LogScope(err_logs):
        err_logs.append("step1")
        _ = 1 / 0
        err_logs.append("step2")  # 报错中断，不会执行到这里
except ZeroDivisionError:
    pass

# 虽然 1/0 报错跳过了 step2，但离开 with 时 __exit__ 必然被触发追加 "exit"
pred_logs = ["enter", "step1", "exit"]
assert pred_logs == err_logs


# 题 2（找错并改正）
class PoolScope:
    def __init__(self):
        self.active = False

    def __enter__(self):
        self.active = True
        return self  # 必须 return self，否则 "as p" 拿到的是 None

    def __exit__(self, exc_type, exc_val, exc_tb):  # 必须写齐 4 个参数
        self.active = False


with PoolScope() as p:
    assert p is not None and p.active is True
assert p.active is False


# 题 3（迁移到梯度/显存守卫）
class InferenceGuard:
    def __init__(self):
        self.grad_enabled = True

    def __enter__(self):
        self.grad_enabled = False
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.grad_enabled = True


guard = InferenceGuard()
assert guard.grad_enabled is True
try:
    with guard as g:
        assert g.grad_enabled is False
        raise RuntimeError("模拟推理中途 OOM 报错")
except RuntimeError:
    pass
assert guard.grad_enabled is True

print("04_solution.py 全部断言校验通过！")
