"""
微课 1.7 课后练习（Exercise）
请按顺序完成以下 3 题，填写 TODO 部分（完成后再与 04_solution.py 核对）。
"""


# =====================================================================
# 题 1（A 类 - 预测输出）【1 题示范 + 2 道待预测】
# =====================================================================
class LogScope:
    def __init__(self, log_list):
        self.log = log_list

    def __enter__(self):
        self.log.append("enter")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.log.append("exit")


# [示范] with 块里 append("work") -> 顺序为 ["enter", "work", "exit"]
demo_logs = []
with LogScope(demo_logs):
    demo_logs.append("work")
pred_example = ["enter", "work", "exit"]
assert demo_logs == pred_example, "示范校验失败"

# TODO 1.1：下面代码故意在 try 里面触发了除零报错，请问报错被接住后，err_logs 最终内容是什么？
err_logs = []
try:
    with LogScope(err_logs):
        err_logs.append("step1")
        _ = 1 / 0   # 故意触发除零报错，直接exit
        err_logs.append("step2")   # 注意：上面报错后这行还会运行吗？不会
except ZeroDivisionError:
    pass

pred_logs = ["enter", "step1", "exit"]   # 把 [] 改成你的预测列表（例如 ["enter", ...]）


# =====================================================================
# 题 2（B 类 - 找错并改正）【带关键提示】
# 提示：下面这个 PoolScope 类想配合 "with PoolScope() as p:" 使用，
#       但藏着 2 个经典 bug：
#       1) __enter__ 里没有返回对象自己，导致 as p 拿到的是 None；
#       2) __exit__ 参数表里少了那 3 个固定的异常参数，运行会报 TypeError。
# 请直接修改下面的 PoolScope 类修复这两个问题！
# =====================================================================
class PoolScope:
    def __init__(self):
        self.active = False

    def __enter__(self):
        self.active = True
        # TODO 2.1：补上返回值，让 "as p" 能接到当前对象本身
        return self

    # TODO 2.2：补全下面 __exit__ 的 3 个异常形参
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.active = False


# =====================================================================
# 题 3（C 类 - 迁移到梯度/显存守卫）【独立完成】
# 场景：模仿 PyTorch 的 torch.no_grad()，自己写一个极简的 InferenceGuard 类。
# 要求：
#   1. __init__(self)：初始化 self.grad_enabled = True
#   2. __enter__(self)：把 self.grad_enabled 设为 False，并返回 self
#   3. __exit__(self, exc_type, exc_val, exc_tb)：把 self.grad_enabled 恢复成 True
# =====================================================================
# TODO 3：完善下面 InferenceGuard 类
class InferenceGuard:
    def __init__(self):
        self.grad_enabled = True

    def __enter__(self):
        self.grad_enabled = False
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.grad_enabled = True
    pass


# =====================================================================
# 自动自检区（全部填写完毕后直接运行本文件即可检验）
# =====================================================================
if __name__ == "__main__":
    assert pred_logs == err_logs, f"题 1 预测有误，实际为 {err_logs}"

    with PoolScope() as p:
        assert p is not None and p.active is True, "题 2 进入 with 后 p.active 应为 True"
    assert p.active is False, "题 2 离开 with 后 p.active 应自动变回 False"

    guard = InferenceGuard()
    assert guard.grad_enabled is True, "题 3 初始 grad_enabled 应为 True"
    try:
        with guard as g:
            assert g.grad_enabled is False, "题 3 进入 with 后 grad_enabled 应为 False"
            raise RuntimeError("模拟推理中途 OOM 报错")
    except RuntimeError:
        pass
    assert guard.grad_enabled is True, "题 3 哪怕中途报错，离开 with 后 grad_enabled 也必须恢复为 True"
    print("恭喜！微课 1.7 全部 3 道练习自检通过！")
