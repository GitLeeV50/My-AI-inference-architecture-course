# AI Infra 工程师进阶与大模型推理部署规划指南（审校升级版）

> **目标定位**：大模型基础设施（AI Infra）/ 大模型推理优化与部署工程师  
> **学习者画像**：计算机专业本科生（408 考研并行推进中：数据结构/OS/计组概念清晰；Python/PyTorch 处于入门打基础阶段）  
> **基准硬件**：NVIDIA GeForce RTX 5060 Ti (16GB, CUDA 13.2, Blackwell 架构)  
> **学习节奏**：**验收标准驱动**（不赶进度、不抄代码过关；结合 408 备考节奏，预计完整周期 **12 ~ 16 周**）  
> **工作区隔离策略**：保持 `self-llm/` 原仓库文件**完全不修改**作为参考资料库；所有个人讲义、笔记、实验代码与压测报告均存放在 [`my_infra_lab/`](./my_infra_lab/) 目录下（已配置 `.gitignore` 严格隔离 3GB+ 本地权重）。  

---

## 目录
1. [个人优劣势与破局策略](#1-个人优劣势与破局策略)
2. [面试级硬核产出物规划（5 项核心交付物）](#2-面试级硬核产出物规划5-项核心交付物)
3. [每站硬性验收标准（Definition of Done）](#3-每站硬性验收标准definition-of-done)
4. [权威教材、开源灯塔与论文精读节奏](#4-权威教材开源灯塔与论文精读节奏)
5. [Datawhale self-llm 课程结构与用法](#5-datawhale-self-llm-课程结构与用法)
6. [完整实战学习路线图（含断点补全）](#6-完整实战学习路线图含断点补全)
7. [硬件适配与显存规划（RTX 5060 Ti 16GB 修正版）](#7-硬件适配与显存规划rtx-5060-ti-16gb-修正版)

---

## 1. 个人优劣势与破局策略

* **核心优势（408 底座）**：你正在以考研标准学习 C 语言、数据结构、操作系统（OS）和计算机组成原理。这些**恰恰是 AI Infra 最底层的核心基石**——例如，vLLM 的 PagedAttention 本质就是 OS 的“虚拟内存分页”；Decode 阶段性能瓶颈就是计组里的“存储墙与带宽受限”。
* **当前短板（工程手感与前沿数学拼图）**：Python/PyTorch 张量操作生疏，缺少线性代数在注意力/量化里的实操直觉。
* **破局策略**：
  1. **先建地图再写代码（Top-Down）**：先通过第零站建立全景认知，再进入编码。
  2. **补齐承重台阶（不跳步）**：先过 Python/PyTorch 核心底座 $\to$ Roofline 度量尺 $\to$ 手写完整 `MiniQwen2` 前向网络（含 RoPE 与 GQA），然后再给它加 KV Cache 与 PagedAttention，绝不写“跑得通但讲不清”的代码。
  3. **正确性优先（Correctness First）**：每一站手写代码必须与 Hugging Face 官方输出**逐 Token 数值对齐**。

---

## 2. 面试级硬核产出物规划（5 项核心交付物）

仅仅照抄 `self-llm` 跑通部署脚本在 AI Infra 面试中几乎没有区分度。本路线图在推进过程中将为你直接沉淀以下 **5 项可放入简历和 GitHub 主页的硬核工程交付物**：

1. **自研 `MiniQwen2` + `mini-vllm` 手写迷你推理引擎**
   * 不依赖 vLLM/transformers 封装，用纯 PyTorch 从零手写完整 Qwen2 前向网络（RMSNorm/RoPE/GQA/SwiGLU）、KV Cache、Continuous Batching 调度器与 PagedAttention 显存页表管理器。
   * **闭环要求**：附带与 Hugging Face 官方模型的**逐 Token Logits 对齐测试**、`BlockManager` 单元测试、架构图与踩坑复盘文档。
2. **单卡消费级 GPU Roofline 与深度 Profiling 报告**
   * 基于 RTX 5060 Ti 显存带宽与实测数据建立 Roofline 模型，定位理论带宽下限与实测间隙，附上 `torch.profiler` Kernel Top-10 耗时拆解与多轮 P50/P99 统计。
3. **OpenAI 兼容在线推理服务 + 并发压测报告**
   * 搭建支持 SSE 流式输出的在线 Serving 接口，模拟真实并发流量压测 TTFT / TPOT / P99 尾延迟曲线，并用排队论直觉（Little's Law）验证并发与吞吐的拐点。
4. **OpenAI Triton 融合算子加速实验**
   * 手写 Fused Softmax 与精简版 FlashAttention 算子，与 `torch.nn.functional.scaled_dot_product_attention` 做**数值精度误差**与**耗时/SRAM 访存量**双对比。
5. **经典论文中文精读导读合集（加餐沉淀）**
   * 围绕 Orca（Continuous Batching）、vLLM（PagedAttention）、FlashAttention、Speculative Decoding、AWQ 等核心论文，每篇沉淀一页核心机制图解 + 3 个深度思考点。

---

## 3. 每站硬性验收标准（Definition of Done）

从阶段 1.5 开始，每一站结束前必须通过以下 **4 项验收**，不达标不盲目推进下一站：

1. **能讲**：合上讲义与代码，能用 5 分钟清晰口述本站在整条推理链路中的位置与因果逻辑。
2. **能算**：能脱离代码手算一道定量题（例如：给定 `config.json` 算单 Token KV 显存、或套用带宽算理论 TPOT 下限）。
3. **能写（可操作正确性对齐）**：
   * **参考端环境锁定**：对齐结构时，HF 参考模型固定使用 `dtype=torch.float32, attn_implementation="eager"`（1.5B FP32 约 6 GiB，单卡可装，先证结构完全正确再切 BF16）；
   * **验证入口与三层指标**：使用 `model(**inputs).logits` 对比前向输出（而非 `generate()`），满足 **`max|Δ| < 1e-2`、余弦相似度 `> 0.999`、Top-1 一致率 `100%`**；切回 BF16 后复测 Top-1 一致率并记录边界数值舍入差异；
   * **对齐失败排查路径（逐层二分法）**：`embedding 输出 -> 第 0 层 hidden_state -> 第 0 层 attention 输出 -> 第 0 层 MLP 输出 -> ... -> 最终 logits`，首次出现大误差处即为 Bug 所在层；
   * **向后传递**：有/无 KV Cache 输出完全一致；PagedAttention 分页版与连续 KV 版输出完全一致。
4. **能测**：输出可复现的性能压测数据（预热 Warmup 后多轮测量，报告中位数与 P50/P99，标注测量环境噪声）。

---

## 4. 权威教材、开源灯塔与论文精读节奏

*(按需提炼或拉取，不一次性堆砌)*
1. **体系课程**：**CMU 10-414《Deep Learning Systems》**（陈天奇 & Zico Kolter 主讲）——建立张量底层实现与计算图认知。
2. **极简代码思想**：**Andrej Karpathy `nanoGPT`** 极简思想结合 **`Qwen2` 现代架构**（方案 A：直接加载真实 `Qwen2.5-1.5B` 权重验证，紧扣推理主线）。
3. **论文中文导读加餐（每站穿插 1 篇）**：
   * 第二站配读：**Orca**（Iteration-level Continuous Batching 原论文）
   * 第三站配读：**vLLM / PagedAttention** 原论文
   * 半站 B / 第四站配读：**AWQ**、**FlashAttention**、**Speculative Decoding**

---

## 5. Datawhale self-llm 课程结构与用法

`self-llm` 原文件保持不动。我们只聚焦 `models/General-Setting/` 和 `models/Qwen2.5/`，将其当作**“对照参考库与靶机”**：

| 模块 | 原教程目的 | 我们的 Infra 视角用法 |
| :--- | :--- | :--- |
| `models/General-Setting/` | pip/conda 换源、模型下载 | 已完成本地 ModelScope 高速拉取流程验证 |
| `01-FastApi 部署调用.md` | 用原生 `transformers` 写 API | 对照参考后端框架，Stage 4 自建流式 SSE 在线服务压测 |
| `03-vLLM 部署调用.md` | 用 vLLM 启动推理服务 | Stage 4 对比手写引擎与工业级 vLLM 的吞吐与 P99 代差 |
| `benchmark_throughput.py` | 简单离线测速 | Stage 4 剖析并升级为带 Roofline 与并发控制的标准压测工具 |

---

## 6. 完整实战学习路线图（含断点补全）

```
第零站   全景概念与术语地图                           ✅ 已完成
   │
   ▼
第一站   5060 Ti 显存实测、靶机剖析与 CUDA 异步机制      ✅ 已完成
   │
   ▼
阶段 1.5 AI Infra 专属 Python & PyTorch 底座特训      👈 当前阶段（4 课讲+例+测）
   │
   ▼
半站 A   GPU 执行模型 + Roofline 定量尺 + torch.profiler（定位 47% 带宽利用率之谜）
   │
   ▼
阶段 2.0 从零手写完整 MiniQwen2 前向网络 + RoPE + GQA 广播（与 HF 逐 Token 对齐）
   │
   ▼
第二站   基于 MiniQwen2 手写自回归解码与 KV Cache（O(N²) -> O(N) + 严格输出对齐）
   │
   ▼
第三站   手撕 PagedAttention 显存分页与 Continuous Batching 原型（含单元测试）
   │
   ▼
半站 B   量化数学专讲（Symmetric/Asymmetric、Scale/Zero-Point、AWQ vs GPTQ）
   │
   ▼
第四站   vLLM/LMDeploy 在线服务化压测（SSE/P99）+ Triton 算子实现 + 论文导读沉淀
```

### 第零站：AI Infra 概念全景图与核心术语先导课（✅ 已完成）
* **配套讲义与笔记**：[`00_LLM_Inference_Panorama.md`](./my_infra_lab/00_LLM_Inference_Panorama.md) | [`ch00_全景认知与术语笔记.md`](./my_infra_lab/notes/ch00_全景认知与术语笔记.md)
* *注：复习时请补全讲义第七章思考题的个人手写回答，作为间隔复习自检。*

### 第一站：5060 Ti 显存实测、靶机剖析与 CUDA 异步机制（✅ 已完成）
* **配套实验与笔记**：[`my_infra_lab/stage1/`](./my_infra_lab/stage1/) | [`ch01_张量显存与CUDA执行机制笔记.md`](./my_infra_lab/notes/ch01_张量显存与CUDA执行机制笔记.md)
* **已完成实证**：
  * `01_tensor_memory_lab.py`：实测 FP32/BF16/INT8 显存、`stride`/`contiguous()` 内存连续性与 `torch.cat` 拷贝陷阱。
  * `02_download_and_inspect.py`：拉取 `Qwen2.5-1.5B-Instruct`（1.544 B），核对 BF16 权重 `2944.40 MB`（0.00 MB 误差）与 GQA 6:1（28 KB/token）。
  * `03_first_inference_profile.py`：完成首次对话与 100/1500/3500 Tokens 压测，吃透 `Warmup`、`synchronize()`、CPU-GPU 流水线与科学压测规范。

### 阶段 1.5：AI Infra 专属 Python & PyTorch 核心底座特训（👈 当前阶段）
* **教学模式**：严格采用「知识讲解 + 示例代码 + 题目考察」三段式，代码放 `my_infra_lab/stage1_5/`，速查手册维护于 `my_infra_lab/notes/ch01_5_Python与PyTorch速查笔记.md`。
* **第 1 课：Python 推理高频语法扫盲**（切片、字典与 `**kwargs` 解包、推导式、`class` 与 `with`）。
* **第 2 课：PyTorch 张量创建、显卡调用与索引赋值**（创建 API、`dtype`/`device`、KV Cache 原地写入与页表整数索引）。
* **第 3 课：维度魔法 —— 变形、转置、拼接与广播**（`view`/`reshape`、`unsqueeze`/`squeeze`、`transpose`/`permute`、`cat`/`stack`、Broadcasting）。
* **第 4 课：核心数学算子、采样策略与数值稳定性**（`@`/`matmul` vs `*`、`softmax` 减 max 防溢出与 BF16 累加误差、`argmax`/`topk`/`top-p`/`temperature`/`repetition_penalty`、`tril`+`masked_fill` 掩码，手写 15 行迷你 Attention）。

### 半站 A：GPU 执行模型 + Roofline 定量分析 + Profiler 工具链（新增关键衔接）
* **为什么必须学这一站**：实验 1.3 中 `Qwen2.5-1.5B` 权重约 2.94 GB，按 RTX 5060 Ti 显存带宽估算，单步 Decode 理论下限约 6~7 ms，但实测为 14.53 ms——究竟是什么吞掉了一半性能？
* **核心内容**：
  * GPU 执行模型基础：SM、Warp（32 线程锁步）、Occupancy（占用率）、HBM vs SRAM 层级、算术强度与 **Roofline 模型**手算。
  * 实战工具链：用 **`torch.profiler`**（及 Nsight Systems 简介）抓取 Decode 单步 Top-10 Kernel 耗时占比（GEMM / Attention / Elementwise / `lm_head` / CPU Launch Gap），把理论与实测差距真正归因落到实处。

### 阶段 2.0：手写完整 `MiniQwen2` 前向网络 + RoPE + GQA（方案 A，核心承重台阶）
* **核心目标**：为 KV Cache 和 PagedAttention 搭建真正的“宿主模型”，补齐必要的线性代数矩阵运算直觉。
* **核心内容**：
  * 手写 **RMSNorm**、**SwiGLU MLP**（`gate/up/down_proj`）、**GQA 广播机制**（2 个 KV 头如何通过 `repeat_interleave(6)` 广播匹配 12 个 Q 头，并推导每一步 4D Shape）。
  * **RoPE（旋转位置编码）**：几何直觉 + 手写 Rotary Embedding，彻底搞懂 Prefill（`position_ids = 0..N-1`）与 Decode（每步只传 `1` 个位置）的传参逻辑。
  * **Qwen2 架构必踩坑速查（核实自本地 `config.json`）**：
    1. `q_proj / k_proj / v_proj` **带有 bias**（不同于 Llama，漏掉会导致 logits 全错）；
    2. `rope_theta = 1000000.0`（$10^6$ 而非传统 $10^4$）；`rms_norm_eps = 1e-06`；
    3. `use_sliding_window = false`（不需实现滑动窗口 mask）；
    4. `tie_word_embeddings = true`（`lm_head` 与 `embed_tokens` 共享权重，safetensors 文件里无独立 `lm_head.weight`）；
    5. 激活函数为 `silu`，MLP 表达式为 `down(silu(gate(x)) * up(x))`。
  * **硬性验收**：按照第 3 节「可操作正确性对齐」规范（FP32 + `eager` + 逐层二分法），确保加载本地 `Qwen2.5-1.5B` 权重后与 HF 官方 `logits` 误差 `< 1e-2`、Top-1 100% 一致。

### 第二站：基于 `MiniQwen2` 手写自回归解码与 KV Cache
* **核心内容**：基于自己写的 `MiniQwen2` 实现无 Cache 版（$O(N^2)$）与带 KV Cache 版（$O(N)$，涵盖 `torch.cat` 写法与静态预分配原地覆写写法对比）。
* **硬性验收**：开启与关闭 KV Cache 在相同 Prompt 下输出必须完全一致；定量验证加速比与 KV 显存增长斜率。（配读论文导读：**Orca**）

### 第三站：用 OS 分页思维手撕 PagedAttention & Continuous Batching 原型
* **⚠️ 期望管理（先看清边界）**：
  * 本站纯 PyTorch 版 PagedAttention 原型（按 `Block Table` 从物理块 `gather` 拼回 KV）**只验证“分页语义正确 + 显存零碎片”**。因 Python 层索引无法算子融合，**实测速度一定会比连续 KV 版更慢，这是正常现象**（真正的加速依赖第四站自定义融合 Kernel）；
  * Continuous Batching 在本站聚焦**调度器模拟**（用模拟请求跑通 Iteration-level 动态插拔与气泡消除），将其直接接入 `MiniQwen2` 跑变长动态批处理设为加分项。
* **核心内容**：编写 `BlockManager`（物理 Block 显存池 + `Block Table` 页表映射 + 单元测试）与 `Continuous Batching` 调度器原型，并将离散页表接入 `MiniQwen2` 验证分页输出一致性。（配读论文导读：**vLLM / PagedAttention**）

### 半站 B：量化数学原理专讲（聚焦核心，不贪多）
* **核心内容**：Symmetric / Asymmetric 量化、Scale 与 Zero-Point 推导、Group-wise 分组量化，以及 GPTQ vs AWQ（1% 显著权重保护）的核心数学与误差来源。

### 第四站：工业级推理引擎压测、在线服务化与 Triton 算子进阶
* **环境前置检查（必做）**：在 **WSL2（Ubuntu 22.04/24.04）** 上对 RTX 5060 Ti（Blackwell `sm_120`）做 `vLLM` / `LMDeploy` / `Triton` 的**最小可用性验证**；若消费级卡与 WSL2 存在临时编译/轮子兼容阻碍，启用**云端单卡（AutoDL 等按小时租用）作为备用 Fallback**。
* **三大实战收官**：
  1. **离线与在线服务化压测（并入服务化与排队论）**：搭建支持 FastAPI + SSE 流式输出的并发服务，对比 `transformers`、`vLLM` / `LMDeploy` 部署 `Qwen2.5-3B (BF16)` 与 `Qwen2.5-7B (AWQ INT4)` 的 TTFT / TPOT / P50 / P99 曲线，用 Little's Law 验证并发拐点。
  2. **OpenAI Triton 算子实战**：手写 Fused Softmax（Core 必做），对比 PyTorch 原生实现及 `F.scaled_dot_product_attention` 的数值误差与耗时。
  3. **汇总与论文导读沉淀**：完成全套 5 项面试级交付物复盘。

### 📌 Core / Stretch 分界与 408 冲刺期砍线预案
> 结合 408 考研备考现实，显式区分**简历底线必做（Core）**与**有余力加餐（Stretch）**：
* **Core（必须完成，不可砍的承重墙）**：`阶段 1.5 -> 半站 A -> 阶段 2.0 -> 第二站 -> 第三站（BlockManager + 调度模拟）-> 第四站（vLLM 压测 + Triton Fused Softmax）`。
* **Stretch（有余力再做，不影响主线）**：Triton 简化版 FlashAttention、vLLM 多卡 TP/PP 源码精读、Prefix Caching（写时复制扩展）、在线服务全套高并发压测、Speculative Decoding 玩具版。
* **时间冲突砍线顺序**：先砍 **Stretch** $\to$ 再压缩 **半站 B**（仅掌握概念与公式）$\to$ **绝不砍阶段 2.0 与第二站**。

---

## 7. 硬件适配与显存规划（RTX 5060 Ti 16GB 修正版）

> **单位口径与修正说明**：  
> 1. **统一单位口径**：全项目显存容量统一使用二进制 **`GiB` / `MiB`**（如 `2944.40 MiB = 2.88 GiB`），硬件带宽统一使用十进制 **`GB/s`**（RTX 5060 Ti 标称 `448 GB/s`）。做 Roofline 计算时需先换算统一：$1\text{ GiB} = 1.0737\text{ GB}$（例如 $2.88\text{ GiB} \approx 3.09\text{ GB}$）。  
> 2. **7B 容量修正**：`Qwen2.5-7B` 真实参数量为 **7.62B**（BF16 权重即占 **~14.2 GiB / 15.2 GB**），在 16 GiB 显卡（需扣除 Windows 桌面显存约 0.8~1.3 GiB）上跑 BF16 几乎必然直接 OOM，不可作为常规压测主力。故调整定位如下：

| 模型规格 | 精度 | 真实参数与权重显存 | 剩余可用显存（KV / 激活） | 修正后的实验定位 |
| :--- | :---: | :--- | :--- | :--- |
| **Qwen2.5-1.5B** | BF16 | 1.54B（实测 **2.88 GiB** / 3.09 GB） | ~11.8 GiB | **Stage 1~3 全程主力靶机**：加载秒级、手写 `MiniQwen2` 与调度验证首选 |
| **Qwen2.5-3B** | BF16 | ~3.09B（约 **5.8 GiB** / 6.2 GB） | ~8.8 GiB | **Stage 4 中等模型与长上下文主力**：足够跑多并发与长文本压测 |
| **Qwen2.5-7B** | INT4 (AWQ) | 7.62B（量化约 **4.2 GiB** / 4.5 GB） | ~10.4 GiB | **Stage 4 量化加速主力**：7B 级别兼顾智商、并发与带宽提速 |
| **Qwen2.5-7B** | BF16 | 7.62B（约 **14.2 GiB** / 15.2 GB） | 不足 0.5 GiB（极易爆） | **OOM 边界反例实验**：专门用于直观演示显存溢出与触发条件 |
