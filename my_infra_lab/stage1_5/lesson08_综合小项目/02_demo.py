"""
微课 1.8 综合演示脚本（Demo —— 串联 1.1 ~ 1.7）
操作要求：
1. 先不要运行！顺着代码把每条请求排序后的纯回答和总 Token 数算出来写在纸上。
2. 写完后再运行脚本，核对你的预测。
"""


class MiniInferSession:
    def __init__(self, eos_id=151645, **kwargs):
        self.eos_id = eos_id
        self.cache = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.cache.clear()
        # 清空缓存

    def extract_reply(self, tokens, input_len):
        reply = tokens[input_len:-1] if tokens[-1] == self.eos_id else tokens[input_len:]   # 截取纯回答。如果最后一个 token 是 eos_id，则不包含它
        self.cache.append(reply)
        return reply


cfg = {"eos_id": 151645, "model": "Qwen2.5-1.5B"}
reqs = [
    {"id": "R1", "input_len": 3, "tokens": [1, 2, 3, 201, 202, 151645]},
    {"id": "R2", "input_len": 2, "tokens": [4, 5, 301, 302, 303, 151645]},
]
ordered_reqs = sorted(reqs, key=lambda r: r["input_len"])   # 按 input_len 升序排序请求

with MiniInferSession(**cfg) as sess:
    replies = [sess.extract_reply(r["tokens"], r["input_len"]) for r in ordered_reqs]   # 提取纯回答，塞列表里
    print("replies:", replies)
    for idx, (r, rep) in enumerate(zip(ordered_reqs, replies), start=1):    # 遍历排序后的请求和对应的纯回答
        print(f"第{idx}个完成 {r['id']} -> 纯回答: {rep}")
    print("总输出词数:", sum(len(rep) for rep in replies))

print("离开会话后缓存:", sess.cache)
