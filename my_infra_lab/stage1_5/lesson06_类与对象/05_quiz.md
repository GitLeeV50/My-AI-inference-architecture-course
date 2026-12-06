# 微课 1.6 隔天自测（Quiz）

> **使用说明**：学完本课的**第二天**，在不看课件和代码的前提下做这 3 题；**答对 $\ge 2/3$** 即可继续下一课，否则回炉复习再战。

---

### 第 1 题（A 类：预测输出）
请写出下面代码最后一行 `print` 的输出结果：
```python
class Box:
    def __init__(self, v):
        self.v = v

    def double(self):
        self.v *= 2

b1 = Box(3)
b2 = Box(10)
b1.double()
print(b1.v, b2.v)
```

<details>
<summary>点击展开答案与解析</summary>

输出：`6 10`  
* **解析**：`b1` 和 `b2` 是各自独立的对象，`b1.double()` 只把 `b1` 自己的 `v` 翻倍成了 `6`，完全不影响 `b2.v`（仍为 `10`）。

</details>

---

### 第 2 题（B 类：找错并改正）
下面代码在调用 `s.step()` 时报错：`TypeError: Stats.step() takes 0 positional arguments but 1 was given`。请问为什么会报错？如何修复？

```python
class Stats:
    def __init__(self):
        self.n = 0

    def step():
        self.n += 1

s = Stats()
s.step()
```

<details>
<summary>点击展开答案与解析</summary>

* **原因**：调用 `s.step()` 时，Python 会暗中把对象 `s` 作为第 1 个参数（`self`）传进去，但 `def step():` 没写任何参数，所以报“接收 0 个参数却传了 1 个”。
* **改法**：补上 `self`：`def step(self):`。

</details>

---

### 第 3 题（C 类：迁移到推理场景）
请用 5~6 行定义一个极简的 `TokenTimer` 类：
* `__init__(self)` 初始化 `self.count = 0`；
* 定义 `tick(self)` 方法，每次调用让 `self.count` 加 `1`，并返回最新的 `self.count`。

<details>
<summary>点击展开答案与解析</summary>

```python
class TokenTimer:
    def __init__(self):
        self.count = 0

    def tick(self):
        self.count += 1
        return self.count
```

</details>
