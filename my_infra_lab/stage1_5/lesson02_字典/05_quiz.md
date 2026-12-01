# 微课 1.2 隔天自测（Quiz）

> **使用说明**：学完本课的**第二天**，在不看课件和代码的前提下做这 3 题；**答对 $\ge 2/3$** 即可进入 1.3，否则回炉复习再战。

---

### 第 1 题（A 类：预测输出）
已知字典 `stats = {"ttft": 19.5, "tpot": 14.5}`，请写出下面两行代码执行后的输出结果：
```python
print(stats.get("ttft", 99.9))
print(19.5 in stats)
```

<details>
<summary>点击展开答案与解析</summary>

1. **`19.5`**  
   `"ttft"` 这个键已经存在于 `stats` 中，所以 `.get()` 会直接返回它真实的对应值 `19.5`，**不会**使用后面的默认值 `99.9`。
2. **`False`**  
   `in` 关键字只检查**键（Key）**是否在字典里，不检查值（Value）。`stats` 的键只有 `"ttft"` 和 `"tpot"`，没有 `19.5`。

</details>

---

### 第 2 题（B 类：找错并改正）
下面代码试图统计不同 Token 组合出现次数时，把列表 `[101, 102]` 当成了字典的键，结果触发报错 `TypeError: unhashable type: 'list'`。请问为什么报错？怎么改最简单？

```python
cache_hits = {}
prefix = [101, 102]
cache_hits[prefix] = 5
```

<details>
<summary>点击展开答案与解析</summary>

* **原因**：Python 列表 `list` 是可变容器，无法计算固定哈希值（unhashable），因此不能作字典的 Key。
* **改法**：把作为键的 `prefix` 转换成不可变的元组 `tuple(prefix)`：
  ```python
  cache_hits[tuple(prefix)] = 5
  ```

</details>

---

### 第 3 题（C 类：迁移到推理场景）
假设某模型的参数字典为 `cfg = {"num_hidden_layers": 28, "num_key_value_heads": 2}`。老版本配置文件里没有 `"tie_word_embeddings"` 字段，若有则读出它的布尔值，若没有则默认认为它是 `True`。请写出**一行代码**完成安全读取并赋值给 `is_tied`。

<details>
<summary>点击展开答案与解析</summary>

```python
is_tied = cfg.get("tie_word_embeddings", True)
```

</details>
