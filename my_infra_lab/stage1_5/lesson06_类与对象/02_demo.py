"""
微课 1.6 演示脚本（Demo）
操作要求：
1. 先不要运行！先在纸上写出最后一行 print 会输出什么。
2. 写完后再运行脚本，核对你的预测。
"""


class SimpleKVCache:
    def __init__(self, max_len):    #   初始化方法，用于设置缓存的最大长度
        self.max_len = max_len  #   设置缓存的最大长度
        self.tokens = []    #   初始化一个空列表，用于存储缓存的 token id。如果改写成 tokens = [] 而不是 self.tokens = []，则 tokens 只是一个局部变量，无法在类的其他方法中访问和修改。 

    def append(self, tid):
        if len(self.tokens) < self.max_len:
            self.tokens.append(tid)


c1 = SimpleKVCache(max_len=3)
c2 = SimpleKVCache(max_len=2)
c1.append(101)
c1.append(102)
c2.append(999)
c2.append(888)
c2.append(777)  # 这个 append 不会生效，因为 c2 的 max_len 是 2，已经满了
print("c1:", c1.tokens, "| c2:", c2.tokens)
