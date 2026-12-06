"""
微课 1.5 演示脚本（Demo）
操作要求：
1. 先不要运行！先在纸上写出下面代码会输出的所有内容。
2. 写完后再运行脚本，核对你的预测。
"""

token_ids = [14880, 11622, 104136]
words = ["请", "用", "解释"]

for idx, tid in enumerate(token_ids):   # enumerate() 函数用于将一个可遍历的数据对象(如列表、元组或字符串)组合为一个索引序列，同时列出数据和数据下标，一般用在 for 循环当中。  
    print(f"第{idx}个 -> {tid}")

for tid, word in zip(token_ids, words): # zip() 函数用于将可迭代的对象作为参数，将对象中对应的元素打包成一个个元组，然后返回由这些元组组成的列表。
    print(f"{tid} <-> {word}")

reqs = [{"id": "A", "len": 120}, {"id": "B", "len": 30}, {"id": "C", "len": 80}]
ordered = sorted(reqs, key=lambda r: r["len"])  # 按长度升序排列，key参数指定一个函数，该函数用于从每个元素中提取用于排序的键值，这里是字典中的"len"键。
print("按长度升序:", [r["id"] for r in ordered])
reversed = sorted(reqs, key=lambda r: r["len"], reverse=True)  # 按长度降序排列
print("按长度降序:", [r["id"] for r in reversed])
