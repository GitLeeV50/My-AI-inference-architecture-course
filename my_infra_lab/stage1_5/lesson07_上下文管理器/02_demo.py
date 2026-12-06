"""
微课 1.7 演示脚本（Demo）
操作要求：
1. 先不要运行！先在纸上写出下面代码会按什么顺序打印哪 4 句话。
2. 写完后再运行脚本，核对你的预测。
"""


class NoGradGuard:
    def __enter__(self):
        print("进入推理：关闭梯度省显存")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        print("退出推理：自动恢复原状")


print("1. 准备阶段")
with NoGradGuard() as guard:
    print("2. 正在运行模型前向计算...")
print("3. 全部结束")
