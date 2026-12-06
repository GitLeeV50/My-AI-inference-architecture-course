# 微课 1.7 隔天自测（Quiz）

> **使用说明**：学完本课的**第二天**，在不看课件和代码的前提下做这 3 题；**答对 $\ge 2/3$** 即可进入 1.8 综合小项目，否则回炉复习再战。

---

### 第 1 题（A 类：预测输出）
请写出下面代码打印的 3 行结果：
```python
class Door:
    def __enter__(self):
        print("A: 开门")
        return "钥匙"

    def __exit__(self, exc_type, exc_val, exc_tb):
        print("C: 关门")

with Door() as item:
    print("B: 拿到", item)
```

<details>
<summary>点击展开答案与解析</summary>

输出：
```text
A: 开门
B: 拿到 钥匙
C: 关门
```
* **解析**：`with ... as item:` 中，`item` 接收的是 `__enter__` 的返回值 `"钥匙"`，退出缩进块时自动调用 `__exit__`。

</details>

---

### 第 2 题（B 类：找错并改正）
下面代码在退出 `with` 时报错 `TypeError: Timer.__exit__() takes 1 positional argument but 4 were given`。请指出原因并修改：

```python
class Timer:
    def __enter__(self):
        return self

    def __exit__(self):
        print("计时结束")

with Timer():
    print("工作中")
```

<details>
<summary>点击展开答案与解析</summary>

* **原因**：`__exit__` 除了 `self`，还必须接收 3 个异常参数（`exc_type, exc_val, exc_tb`），不能只写一个 `self`。
* **改法**：把第 5 行改为 `def __exit__(self, exc_type, exc_val, exc_tb):`。

</details>

---

### 第 3 题（C 类：迁移到推理场景）
你写了一个文件读取函数需要读取模型目录下的 `config.json`（utf-8 编码），为了防止中途报错导致文件句柄泄漏，请用 `with open(...) as f:` 写出读取全部文本并赋值给 `text` 的 **2 行代码**。

<details>
<summary>点击展开答案与解析</summary>

```python
with open("config.json", "r", encoding="utf-8") as f:
    text = f.read()
```

</details>
