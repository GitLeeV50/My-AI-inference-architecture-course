"""
微课 1.1 练习参考答案（Solution）
请先独立完成 03_exercise.py 后再打开核对！
"""

# 题 1（预测输出）
data = [10, 20, 30, 40, 50, 60]
pred_1 = 50                 # -1 是 60，-2 是倒数第二个 50
pred_2 = [30, 40, 50]       # 从下标 2 (30) 开始，到倒数第 1 个 (-1, 即 60) 为止且不含 60

assert pred_1 == data[-2]
assert pred_2 == data[2:-1]

# 题 2（找错并改正）
seq = [1001, 1002, 1003, 1004]
bug_last = seq[-1]                    # 改用负数索引 -1，避免 len(seq) 越界 IndexError
bug_first_half = seq[0 : len(seq) // 2]  # 改用整数除法 //，避免浮点数 2.0 触发 TypeError

assert bug_last == 1004
assert bug_first_half == [1001, 1002]

# 题 3（迁移到推理任务）
outputs = [11, 22, 33, 44, 55, 66, 77, 151645]
input_len = 3

is_eos = (outputs[-1] == 151645)      # 取末尾词判断是否等于结束符
clean_reply = outputs[input_len:-1]   # 跳过前 3 个输入，甩掉最后 1 个 <EOS>
tail_two = clean_reply[-2:]           # 从倒数第 2 个切到末尾，即最后 2 个词

assert is_eos is True
assert clean_reply == [44, 55, 66, 77]
assert tail_two == [66, 77]

print("04_solution.py 全部断言校验通过！")
