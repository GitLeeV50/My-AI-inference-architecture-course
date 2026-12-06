# 微课 1.8 隔天自测（Python 篇结业总测）

> **使用说明**：学完本课的**第二天**，在不看课件和代码的前提下做这 3 题；**答对 $\ge 2/3$** 即正式结业 Python 篇，迈入 PyTorch 核心微课！

---

### 第 1 题（A 类：预测输出）
请写出下面代码最后一行 `print` 的结果：
```python
reqs = [{"id": "A", "toks": [1, 2, 3, 99]}, {"id": "B", "toks": [4, 5, 99]}]
res = [r["id"] for r in sorted(reqs, key=lambda x: len(x["toks"]))]
total = sum(len(r["toks"][:-1]) for r in reqs)
print(res, total)
```

<details>
<summary>点击展开答案与解析</summary>

输出：`['B', 'A'] 5`  
* **解析**：`B` 长度为 3 小于 `A` 的 4，排序后为 `['B', 'A']`；各自去掉最后 1 个元素后长度分别为 3 和 2，总和为 `5`。

</details>

---

### 第 2 题（B 类：找错并改正）
下面代码在执行时连续犯了 2 个错误，请分别指出并改写正确：

```python
class Guard:
    def __init__(self, eos=151645):
        self.eos = eos
    def __enter__(self):
        return self
    def __exit__(self):
        print("清理")

cfg = {"eos": 2, "device": "cuda"}
with Guard(**cfg) as g:
    print(g.eos)
```

<details>
<summary>点击展开答案与解析</summary>

1. `Guard.__init__` 没加 `**kwargs`，解包 `**cfg` 时多出的 `"device"` 会报 `unexpected keyword argument` $\implies$ 改为 `def __init__(self, eos=151645, **kwargs):`。
2. `__exit__` 缺少 3 个异常参数 $\implies$ 改为 `def __exit__(self, exc_type, exc_val, exc_tb):`。

</details>

---

### 第 3 题（C 类：迁移到推理场景）
你拿到了模型输出字典 `out = {"input_len": 2, "tokens": [10, 20, 30, 40, 151645]}`。请用两行代码实现：
1. 安全取出 `"eos_id"`（默认 `151645`）；
2. 若 `tokens[-1]` 等于这个 `eos_id`，切出不含输入和结束符的纯回答，赋值给 `ans`。

<details>
<summary>点击展开答案与解析</summary>

```python
eos_id = out.get("eos_id", 151645)
ans = out["tokens"][out["input_len"]:-1] if out["tokens"][-1] == eos_id else out["tokens"][out["input_len"]:]
```

</details>
