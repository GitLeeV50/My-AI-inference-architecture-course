# 阶段 1.5 速查笔记：AI Infra 专属 Python & PyTorch 核心语法

> **定位**：写推理引擎和压测脚本时的随手速查表（对照 408 C 语言思维，随第 1~4 课推进持续增补）。

---

## 第一课：Python 推理高频语法速查

| 语法特性 | 常见写法 | 408 C 语言对照理解 | 在大模型源码中的典型用途 |
| :--- | :--- | :--- | :--- |
| **负数索引** | `arr[-1]`、`arr[-2]` | 等价于 `arr[len - 1]` | 取刚刚生成的最后一个 Token ID |
| **半开切片** | `arr[start:end]`、`arr[3:]`、`arr[:100]` | 左闭右开 `[start, end)`；不修改原数组结构 | `outputs[0, input_len:]` 截出纯回答；`full_ids[:length]` 控长 |
| **字典安全读取** | `d.get("k", default)` | 类似防空指针：键不存在不崩溃而是返回默认值 | 读取 `config.json` 可选字段 `cfg.get("head_dim", ...)` |
| **字典解包** | `func(**d)` | 自动把字典 `{"a": 1, "b": 2}` 拆成 `a=1, b=2` 传参 | `model.generate(**inputs)` 一键展开 `input_ids` 和 `attention_mask` |
| **整除运算符** | `1536 // 12` | C 语言的整数除法 `1536 / 12`（Python 单斜杠 `/` 会变小数 `128.0`！） | 计算 `head_dim = hidden_size // num_heads`（维度必须是整数） |
| **列表推导式** | `[x * 2 for x in arr if x > 0]` | 把 `for` 循环 + 条件判断 + `push_back` 压缩成一行 | 批量处理层名、过滤参数 |
| **生成器求和** | `sum(p.numel() for p in params)` | 边遍历边累加，不申请额外数组内存 | 统计全模型参数量与总字节数 |
| **`enumerate`** | `for idx, val in enumerate(arr):` | 一次循环同时拿到下标 `idx` 和元素 `val` | 逐个打印 Token 序号与解码文本 |
| **类与 `self`** | `class Foo:` + `def __init__(self):` | `struct` 结构体 + 构造函数；`self` 即 C++/Java 的 `this` 指针 | 封装 `TimingStreamer`、`BlockManager`、`MiniQwen2` |
| **`with` 上下文** | `with torch.no_grad():` | 类似 C++ RAII：进块自动开启/加锁，出块无论是否异常必自动释放 | 关闭梯度引擎、自动关闭文件 `with open(...)` |
