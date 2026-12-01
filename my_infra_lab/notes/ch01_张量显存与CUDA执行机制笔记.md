# 第一站课堂笔记：张量显存与 CUDA 执行机制

> **整理依据**：实验 `1.1 ~ 1.3` 实测数据 + 课堂深度问答（随学习进度持续增补维护）  
> **基准设备**：NVIDIA GeForce RTX 5060 Ti (16GB) + PyTorch `2.15.0+cu132`

---

## 一、PyTorch 核心张量与显存底层（实验 1.1）

* **显存双账本核对法**：
  * **理论显存**：`theory_mb = tensor.numel() * tensor.element_size() / (1024**2)`
  * **实测显存**：`delta_mb = (after_bytes - before_bytes) / (1024**2)`（通过 `torch.cuda.memory_allocated()` 获取）
  * *注意*：PyTorch CUDA Allocator 会做硬件内存对齐（最小按 512 Bytes 倍数分配），极小张量的实测占用会大于理论值。
* **物理一维存储与“读法说明书”**：
  * 显卡物理显存里只有一维连续数组（首地址 `data_ptr()`）；逻辑形状由元数据 `shape` 和步长 `stride()` 决定（与 408 C 语言二维数组行优先寻址完全一致）。
  * **零拷贝视图操作**：`transpose()`、`unsqueeze()`、`view()` 只改元数据，**不搬运显存**（`data_ptr()` 不变）。
  * **触发搬家的操作**：`view()` 要求底层物理连续（`is_contiguous() == True`），否则抛 `RuntimeError`；调用 `.contiguous()`（或对不连续张量调用 `.reshape()`）会触发真实的显存分配与重排拷贝。
* **KV Cache 形状与 `torch.cat` 陷阱**：
  * 行业标准 4 维形状：`[Batch, KV_Heads, Seq_Len, Head_Dim]`。
  * 朴素 `torch.cat` 每次拼接都会**申请全新大显存并完整拷贝旧缓存**（$O(N^2)$ 拷贝开销），这直接催生了预分配池与 **PagedAttention**（逻辑连续 + 物理离散 + Block Table 页表 + 支持查表读取的自定义 Kernel）。

---

## 二、模型蓝图 `config.json` 与权重透视（实验 1.2）

以实测靶机 **`Qwen2.5-1.5B-Instruct`**（精确参数 `1,543,714,304`，BF16 理论与实测显存均为 `2944.40 MB`，误差 `0.00 MB`）为例：

* **关键配置参数速读**：
  * `num_hidden_layers=28`、`hidden_size=1536`、`intermediate_size=8960`（MLP 中间维度）。
  * `num_attention_heads=12`、`num_key_value_heads=2` $\implies$ **GQA 压缩比 6:1**，单 Token KV 显存仅 `28.00 KB`（千字仅 `27.34 MB`）。
  * `tie_word_embeddings=true`：输入嵌入与输出 `lm_head` 共用同一份 `445.12 MB` 权重；`eos_token_id=151645` 用于控制 Decode 终止。
* **谁才是显存大户？**：
  * **MLP 占 ~75%**（`gate/up/down_proj`，是静态权重和 Decode 带宽搬运的绝对主力）；
  * **词表占 ~15%**；
  * **Attention 静态权重仅占 ~10%**（主要吃的是随序列长度增长的动态 KV Cache）。

---

## 三、真实推理性能画像（实验 1.3）

在 RTX 5060 Ti 上固定生成 `64` Tokens、改变输入长度的实测对比：

| Input Tokens | TTFT (ms) | TPOT (ms) | Decode 速度 | Peak VRAM (MB) | Extra 增量 (MB) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **100** | 19.58 | 14.53 | 68.8 tok/s | 2983.78 | 39.38 |
| **1500** | 108.46 | 14.53 | 68.8 tok/s | 3087.05 | 142.65 |
| **3500** | 256.26 | 15.32 | 65.3 tok/s | 3262.99 | 318.59 |

* **核心物理印证**：
  1. **TTFT 暴涨 13 倍**：Prefill 是 **Compute-bound**，并行处理 3500 词计算量骤增。
  2. **TPOT 几乎不变**：Decode 是 **Memory-bandwidth-bound**，每步主要耗时在搬运固定的 `2944 MB` 模型权重，多读几十 MB KV Cache 影响不足 1 ms。
  3. **Extra 显存来源**：`3564` 词 KV Cache 理论约 `97.4 MB`，其余 `~221 MB` 是长序列 Prefill 瞬间膨胀出的**激活值（Activations）峰值**。

---

## 四、CUDA 异步执行与 `torch.cuda.synchronize()` 深挖

### 1. 到底同步了什么？
* **同步的对象**：当前进程（CUDA Context）内，**当前 CPU 线程**与 **GPU 命令队列（CUDA Stream，本质是一个 FIFO Ring Buffer 环形队列）**的执行进度。
* **不是 OS 进程调度队列**：它不干涉操作系统调度其他无关进程，而是在当前进程的 CUDA Stream 里插一个**栅栏（Fence / Barrier）**，阻塞当前 CPU 线程，直到 GPU 把队列里此前积压的所有核函数（Kernel）和内存拷贝全部执行完毕并追平进度，才放行 CPU 继续往下跑。

### 2. “清场”与三明治计时法则
```text
[sync() 清场] ──> [记 t0] ──> [发射 GPU 任务] ──> [sync() 设栅栏] ──> [记 t1]
```
* **计时前加（清场）**：确保队列里上一轮测试残留的异步任务彻底排空，避免把旧账算进本次计时。
* **计时后加（设栅栏）**：必须在掐停表 `t1` **之前**调用 `synchronize()`，强迫 CPU 等到 GPU 真正算完再停表；否则测到的只是“CPU 往队列扔任务单”的零点几毫秒。

### 3. 什么是 CPU–GPU 异步流水线？
* **谁指挥谁？**：GPU 依然完全听 CPU 指挥（不会自己主动找活干），但指挥方式不是“算一步等一步”，而是 **CPU 连续不停往队列里提前塞满几十层算子的任务单**，GPU 像流水线工厂一样无缝衔接消费队列。
* **核心收益（掩盖开销）**：GPU 算第 1 层的同时，CPU 已经在准备第 2~10 层的指令，用 GPU 计算耗时掩盖 CPU 发射耗时。
* **流水线杀手（隐式同步）**：在循环里调用 `.item()`、`.cpu()`、`.numpy()` 或 `print(gpu_tensor)`，CPU 会因必须立刻读取结果而强行停下来死等 GPU，打断流水线。
* **终极解脱**：当 Decode 算得太快、CPU 发射指令跟不上时（Launch Bound），用 **CUDA Graph（静态图）**把整条指令流提前录在 GPU 显存里，CPU 只需发 1 条指令即可让 GPU 自主跑完几十层。

---

## 五、Warmup（预热）与生产集群实战

### 1. 五大冷启动成因按真实耗时排序（从大到小）
1. **算子 JIT 编译 / 静态图编译与寻优（秒级 $\sim$ 分钟级，影响最大！）**：特别是开启 `torch.compile`、Triton、CUDA Graph 捕获，或运行在国产 NPU 上时，首次遇到新张量形状会触发耗时极长的图编译与核函数生成。
2. **CUDA / 驱动上下文与算子库懒加载（数百毫秒 $\sim$ 秒级）**：首次调算子时才加载 `cuBLAS`/`cuDNN` 句柄并分配 Workspace。
3. **显存缓存池冷启动 & 硬件睿频 `P8 -> P0`（数十 $\sim$ 数百毫秒）**：PyTorch Caching Allocator（类似 OS Slab 内存池）初期频调慢速 `cudaMalloc()`；显卡从省电休眠档升压至满血频率。
4. **硬件 Cache / TLB 冷缺失（微秒 $\sim$ 毫秒级）**：首轮指令与页表缓存（Compulsory Miss）未命中。

> **纠正认知**：在纯单卡原生动态图下，懒加载 + 显存池 + 硬件降频共同占大头；但在现代高性能编译态或异构加速卡下，**图编译与算子寻优才是冷启动耗时最恐怖的罪魁祸首**。

### 2. 实际生产环境（如华为昇腾 NPU 集群）中 Warmup 的关键影响
* **昇腾 NPU（Ascend / CANN / MindIE）强依赖静态图分档**：昇腾对动态形状（Dynamic Shape）不如 GPU 灵活，高度依赖**图编译与分档（Gear / Bucket）**——提前把常见长度（如 `128 / 512 / 1024 / 2048`）的图编好缓存下来。如果不做 Warmup，线上第一个真实用户发来一个新长度请求，NPU 现场触发 CANN 算子编译，**首字延迟（TTFT）可能直接飙到几十秒甚至触发网关超时雪崩！**
* **多卡集合通信建链（NCCL / HCCL）**：集群首次执行 `All-Reduce` 通信时才建立跨卡/RDMA 通信环与缓冲区，耗时极长。
* **工业级标准上线流程**：推理 Pod 启动后，先由内部脚本发送覆盖常见并发与长度档位的 **Dummy 假请求**跑完 Warmup（同时完成显存测算与 CUDA Graph / NPU 静态图捕获），确认无 OOM 且延迟达标后，K8s **Readiness Probe（就绪探针）** 才将该节点放行接入真实用户流量。

---

## 六、PyTorch 推理实操规范与科学压测方法论（实验 1.3 增补）

### 1. 黑盒拆解计时法（`TimingStreamer` 回调机制）
* **借回调插秒表**：通过继承 `BaseStreamer` 重写 `put()` 和 `end()`，在不改动 `model.generate()` 源码的前提下，精准抓拍 **首字（TTFT）** 与 **终点（TPOT）**。
* **三个计时防坑细节**：
  1. **跳过首次 Prompt**：`generate()` 启动时会先把输入 Prompt 传给 `put()` 一次，需用 `has_received_prompt` 标志位跳过，避免把 0.01 ms 误记为 TTFT。
  2. **TPOT 分母必须减 1**：首字耗时已归入 TTFT，剩下 `num_generated - 1` 个字才是 Decode 阶段逐字生成的步数。
  3. **首尾各同步一次即可**：仅在首字和 `end()` 处调 `torch.cuda.synchronize()`，中间过程绝不同步，防止人为打断 CPU–GPU 异步流水线。

### 2. PyTorch 推理高频工程铁律
* **`model.eval()` + `with torch.no_grad():` 成对出现**：前者关闭 Dropout 等训练态行为；后者关闭反向传播梯度图追踪，算完一层即释放中间缓存，大幅省显存。
* **`apply_chat_template(..., add_generation_prompt=True)`**：为 Instruct 对话模型自动补齐 ChatML 角色边界标签及结尾的 `<|im_start|>assistant\n`。
* **字典解包与张量搬运**：`tokenizer(..., return_tensors="pt").to("cuda")` 返回含 `input_ids` / `attention_mask` 的类字典对象，配合 `**inputs` 自动解包传参。
* **纯回答切片与峰值水位**：`outputs[0, input_len:]` 剔除输入前缀得到纯生成内容；推理前调 `torch.cuda.reset_peak_memory_stats()` 清零记录，推理后用 `torch.cuda.max_memory_allocated()` 抓拍极易触发 OOM 的真实最高显存水位；压测时用 `do_sample=False`（贪婪解码）保证结果 100% 可复现。

### 3. 科学 Benchmark 压测方法论与微波动归因
* **单变量精确控长**：不在中文字符层面截断（分词密度不均），而是先 `encode()` 成长 ID 列表后切片 `full_ids[:length]` 精准对齐 `100 / 1500 / 3500` Tokens，并用 `min_new_tokens == max_new_tokens` 锁死输出长度防止提前 `<EOS>`。
* **Decode 真实带宽账单**：$\text{单步读取量} = \text{静态权重 (2944 MB)} + \text{历史 KV Cache}$。当输入从 100 增至 3500 时，KV Cache 从 `4.5 MB` 涨到 `97.4 MB`（占权重 ~3.3%），叠加注意力点积增长，导致 TPOT 从 `14.53 ms` 微涨至 `15.32 ms`（`+0.79 ms`）。
* **SDPA / FlashAttention 显存验证**：1500 $\to$ 3500 Tokens 时 Extra 显存呈 $O(N)$ 线性增长（`142.65 -> 318.59 MB`）而非 $O(N^2)$ 爆炸，印证新版框架底层已默认启用分块注意力算子，未将注意力方阵实体化写回 HBM。
* **系统噪声与 WDDM 抖动**：Windows 桌面渲染共享显卡及 OS 线程调度会引入 $\pm 0.2 \sim 0.5\text{ ms}$ 的测量抖动；正式工业压测需在无桌面 Linux 服务器上跑多轮取中位数。
