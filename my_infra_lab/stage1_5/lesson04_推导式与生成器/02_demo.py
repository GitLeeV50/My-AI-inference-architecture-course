"""
微课 1.4 演示脚本（Demo）
操作要求：
1. 先不要运行！先在纸上写出下面 4 个 print 会输出什么。
2. 写完后再运行脚本，核对你的预测。
"""

seq_lens = [128, 512, 1024, 256]

doubled = [n * 2 for n in seq_lens]
print("长度翻倍:", doubled)# [256, 1024, 2048, 512]

doubled = (n * 2 for n in seq_lens)
print("打印的是:", doubled)# 如果是生成器对象，打印出来的就是 <generator object <genexpr> at 0x...>

big_reqs = [n for n in seq_lens if n >= 512]
print("长请求:", big_reqs)# [512, 1024]

total_tokens = sum(n for n in seq_lens)
print("总Token数:", total_tokens)# 1920

big_total = sum(n for n in seq_lens if n >= 512)
print("长请求总Token数:", big_total)# 1536

big_total = sum(n for n in seq_lens if n > 512)
print("长请求总Token数:", big_total)# 1024
