# 微课 1.4 隔天自测（Quiz）

> **使用说明**：学完本课的**第二天**，在不看课件和代码的前提下做这 3 题；**答对 $\ge 2/3$** 即可继续下一课，否则回炉复习再战。

---

### 第 1 题（A 类：预测输出）
请写出下面两行代码的输出：
```python
latencies = [15, 30, 120, 45]
fast = [ms for ms in latencies if ms < 50]
print(fast, sum(fast))
```

<details>
<summary>点击展开答案与解析</summary>

输出：`[15, 30, 45] 90`  
* **解析**：`if ms < 50` 过滤掉了 `120`，保留 `[15, 30, 45]`，求和为 `90`。

</details>

---

### 第 2 题（B 类：找错并改正）
下面代码想取出翻倍后列表的最后一个值，运行却报 `TypeError: 'generator' object is not subscriptable`。请指出错误原因并改正：

```python
vals = (x * 2 for x in [5, 10, 15])
print(vals[-1])
```

<details>
<summary>点击展开答案与解析</summary>

* **原因**：用了圆括号 `(...)` 造出的是生成器（`generator`），不支持 `[-1]` 索引取值。
* **改法**：把圆括号改成方括号 `[...]` 造出列表：
  ```python
  vals = [x * 2 for x in [5, 10, 15]]
  print(vals[-1])
  ```

</details>

---

### 第 3 题（C 类：迁移到推理场景）
假设列表 `layer_bytes = [1048576, 2097152, 524288]` 记录了模型 3 层权重各自占用的字节数（Bytes）。请写出**一行代码**，用生成器表达式算出总占用字节数并直接换算成 MB（除以 `1024**2`），赋值给 `total_mb`。

<details>
<summary>点击展开答案与解析</summary>

```python
total_mb = sum(b for b in layer_bytes) / (1024**2)
# 或更简洁：total_mb = sum(b / (1024**2) for b in layer_bytes)
```

</details>
