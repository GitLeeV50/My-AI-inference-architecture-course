"""
微课 1.3 演示脚本（Demo）
操作要求：
1. 先不要运行！先在纸上写出下面两次调用 mock_generate 会打印什么。
2. 写完后再运行脚本，核对你的预测。
"""


def mock_generate(input_ids, max_new_tokens=64, do_sample=False, **kwargs):# 如果没有**kwargs，调用时传入的额外参数会报错   
    print("input_ids:", input_ids)
    print("max_new_tokens:", max_new_tokens, "| do_sample:", do_sample)
    print("额外参数 kwargs:", kwargs)


inputs = {"input_ids": [101, 102, 103], "attention_mask": [1, 1, 1]}

mock_generate([101, 102], 32)
print("---")
mock_generate(**inputs, do_sample=False)
