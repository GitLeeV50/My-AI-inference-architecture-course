"""
微课 1.4 练习参考答案（Solution）
请先独立完成 03_exercise.py 后再打开核对！
"""

# 题 1（预测输出）
nums = [2, 4, 6, 8]
pred_1 = [20, 40]  # 过滤出 2, 4，各乘以 10
pred_2 = 28        # 过滤出 6, 8，乘 2 得 12, 16，求和 28

assert pred_1 == [x * 10 for x in nums if x <= 4]
assert pred_2 == sum(x * 2 for x in nums if x > 4)

# 题 2（找错并改正）
items = [x * 2 for x in [10, 20, 30]]  # 改用方括号列表推导式，才支持 items[0] 索引
first_item = items[0]
sum_0_to_4 = sum(x for x in range(5))  # 用 range(5) 生成 0~4 的可迭代序列

assert first_item == 20
assert sum_0_to_4 == 10

# 题 3（迁移到推理统计）
kv_mbs = [12, 55, 8, 120, 30]
kv_kbs = [mb * 1024 for mb in kv_mbs]
heavy_total_mb = sum(mb for mb in kv_mbs if mb > 20)

assert kv_kbs == [12288, 56320, 8192, 122880, 30720]
assert heavy_total_mb == 205

print("04_solution.py 全部断言校验通过！")
