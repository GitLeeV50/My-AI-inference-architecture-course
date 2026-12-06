# 微课 1.5 隔天自测（Quiz）

> **使用说明**：学完本课的**第二天**，在不看课件和代码的前提下做这 3 题；**答对 $\ge 2/3$** 即可继续下一课，否则回炉复习再战。

---

### 第 1 题（A 类：预测输出）
请写出下面两行代码的输出：
```python
names = ["Prefill", "Decode"]
for idx, name in enumerate(names, start=1):
    print(idx, name)
```

<details>
<summary>点击展开答案与解析</summary>

输出：
```text
1 Prefill
2 Decode
```
* **解析**：`start=1` 让 `enumerate` 从 `1` 开始编号而不是默认的 `0`。

</details>

---

### 第 2 题（B 类：找错并改正）
下面代码试图按 `"ttft"` 从小到大排序 3 次测试结果，运行时却报 `TypeError: '<' not supported between instances of 'dict' and 'dict'`。请改正：

```python
runs = [{"tag": "run1", "ttft": 25}, {"tag": "run2", "ttft": 18}]
best = sorted(runs)
```

<details>
<summary>点击展开答案与解析</summary>

* **原因**：字典之间无法直接用 `<` 比较大小，必须提供 `key=` 参数指定排序字段。
* **改法**：
  ```python
  best = sorted(runs, key=lambda r: r["ttft"])
  ```

</details>

---

### 第 3 题（C 类：迁移到推理场景）
在调试模型输出时，你手里有 `ids = [101, 102]` 和对应的概率 `probs = [0.85, 0.12]`。请写出使用 `zip(...)` 的**两行循环代码**，逐对打印出类似 `101 -> 0.85` 的内容。

<details>
<summary>点击展开答案与解析</summary>

```python
for tid, p in zip(ids, probs):
    print(f"{tid} -> {p}")
```

</details>
