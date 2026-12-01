"""
微课 1.1 演示脚本（Demo）
操作要求：
1. 先不要运行！先在纸上写出下面 5 个 print 会输出什么。
2. 写完后再运行脚本，核对你的预测。
"""

tokens = [101, 102, 103, 201, 202, 151645]
input_len = 3

print("最后一个:", tokens[-1])
print("输入部分:", tokens[:input_len])
print("纯回答:", tokens[input_len:-1])

nums = [10, 20, 30, 40, 50]
print("隔一个取:", nums[::2])
print("全部倒序:", nums[::-1])
