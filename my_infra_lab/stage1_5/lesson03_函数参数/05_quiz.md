# 微课 1.3 隔天自测（Quiz）

> **使用说明**：学完本课的**第二天**，在不看课件和代码的前提下做这 3 题；**答对 $\ge 2/3$** 即可进入 1.4，否则回炉复习再战。

---

### 第 1 题（A 类：预测输出）
观察下面函数定义与调用，写出打印输出：
```python
def f(a, b=10, **kwargs):
    print(a + b, kwargs)

params = {"a": 5, "c": 99}
f(**params)
```

<details>
<summary>点击展开答案与解析</summary>

输出：`15 {'c': 99}`  
* **解析**：`a` 接收 `5`，`b` 未传使用默认值 `10`（相加得 `15`），多余的键 `'c': 99` 被收进 `kwargs` 字典。

</details>

---

### 第 2 题（B 类：找错并改正）
下面代码运行时报 `TypeError: start() got multiple values for keyword argument 'port'`，请解释原因并给出改法：

```python
def start(host, port=8000):
    print(host, port)

cfg = {"host": "127.0.0.1", "port": 8080}
start(**cfg, port=9000)
```

<details>
<summary>点击展开答案与解析</summary>

* **原因**：`cfg` 字典里已经有 `"port": 8080`，解包时又在外部显式写了 `port=9000`，导致 `port` 收到了两个冲突的值。
* **改法**：如果想以 `9000` 为准，删掉字典里的 `"port"` 或先弹出；如果想以 `cfg` 里的 `8080` 为准，直接写 `start(**cfg)` 即可。

</details>

---

### 第 3 题（C 类：迁移到推理场景）
Tokenizer 已经返回了打包字典 `inputs = {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1]}`。现在要调用 `model.generate(...)`，同时要求最多生成 `128` 个新词并关闭采样（`do_sample=False`）。请写出**一行调用代码**。

<details>
<summary>点击展开答案与解析</summary>

```python
model.generate(**inputs, max_new_tokens=128, do_sample=False)
```

</details>
