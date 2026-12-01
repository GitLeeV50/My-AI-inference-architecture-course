# 《AI Infra 学习规划》第二轮评审报告（针对审校升级版）

> **评审对象**：[`AI_Infra_Learning_Roadmap.md`](./AI_Infra_Learning_Roadmap.md)（审校升级版）及配套 [`my_infra_lab/`](./my_infra_lab/)
> **评审视角**：专业授课老师 / 工业界 AI Infra 工程师
> **评审维度**：知识全面且精准 / 自下而上环环相扣 / 基础牢固 / 成果可延续
> **评审轮次**：第二轮（首轮报告见本文末「附录：首轮问题追踪」）
> **评审日期**：2026-11-29
> **结论摘要**：修订质量高，首轮 6 个 🔴 缺口已全部补入主路线；规划从「漂亮的地图」升级为「可执行的施工图」。本轮剩余问题集中在**正确性对齐的操作定义、第三站的期望管理、以及工程可复现性**，属"最后一公里"性质。

---

## 一、本轮修订核验（逐条对照首轮问题）

| 首轮问题 | 状态 | 核验证据 |
| :--- | :---: | :--- |
| 缺「完整 Transformer 前向」承重台阶 | ✅ 已补 | 新增「阶段 2.0 手写 `MiniQwen2`」，含 RMSNorm/SwiGLU/GQA/RoPE |
| RoPE / position_ids 缺席 | ✅ 已补 | 阶段 2.0 明确 Prefill `0..N-1`、Decode 单位置传参 |
| 缺 Roofline 定量工具 | ✅ 已补 | 新增「半站 A」，并点名 47% 带宽利用率之谜 |
| 7B BF16 在 16GB OOM，表格乐观 | ✅ 已修正 | 第 7 节改为 7.62B/15.2GB，降级为 OOM 反例；新增 3B 主力 |
| 无正确性测试，引擎"快但胡说" | ✅ 已补 | DoD 第 3 条 + 交付物 1「逐 Token Logits 对齐」 |
| 采样策略/数值稳定性缺失 | ✅ 已补 | 第 4 课扩写 top-p/temperature/softmax 减 max |
| profiling 工具链零提及 | ✅ 已补 | 半站 A：`torch.profiler` Top-10 Kernel |
| 量化数学 / TP-PP / 服务化缺失 | ✅ 已补 | 半站 B + 第 2/3 条交付物 |
| 产出物 3 项偏薄 | ✅ 已升级 | 扩为 5 项，含在线服务与论文导读 |
| WSL2 + Blackwell 兼容风险 | ✅ 已补 | 第四站前置检查 + AutoDL fallback |
| 时间估算过紧（2~6 周） | ✅ 已放宽 | 12~16 周、验收驱动 |
| 3GB 权重误入库风险 | ✅ 已修复 | `.gitignore` 存在，`git check-ignore` 确认 `model.safetensors` 被忽略 |
| `03` 脚本版本注释错误 | ✅ 已修复 | 已改为「新版（4.56+/5.x）`dtype=`，旧版 `torch_dtype=`」 |
| ch00 五道思考题留空 | ⚠️ 部分 | 仍有待作答；规划已列为间隔复习任务，可接受 |
| `stage1_5/` 讲练测未落地 | ❌ 未完成 | 目录仍不存在，四课仍只有标题（见 2.3） |

> **总体判断**：**方向性问题已全部解决，剩下的都是工程质量与"怎么把它真正做出来"的问题。** 这份规划现在值得开始执行，而不是继续改。

---

## 二、仍然存在的缺口（按优先级）

### 🔴 2.1 "100% 一致"尚未给出可操作定义（本轮最重要）

DoD 写「与 HF 官方逐 Token 贪婪解码 100% 一致」，方向完全正确，但**缺三个必要限定**，否则弱基础学习者极可能在第一次对齐失败时陷入"改到怀疑人生"：

1. **参考实现的条件没锁死**：HF 的 `attn_implementation` 可能是 `sdpa`/`flash_attention_2`/`eager`，三者数值路径不同；bf16 下不同 kernel 的舍入差异足以让个别 token 的 argmax 翻转。**参考端必须固定为 `attn_implementation="eager"` + `torch_dtype=torch.float32`**（1.5B 的 fp32 约 6 GB，16GB 装得下），先证明"结构对了"，再切 bf16 谈性能。
2. **"一致"的度量没定义**：只顾贪心 token 相同太脆弱。建议定义三层指标：`logits` 最大绝对误差 < 1e-2、余弦相似度 > 0.999、固定 prompt 集上 top-1 一致率 = 100%；再加一个 **perplexity / KL 散度** 作为整体健康度。
3. **验证入口用错会白忙**：必须用 `model(**inputs)` 的 **forward logits** 对比，而不是 `generate()`（后者不返回 logits）。这一点不写清楚，学生会卡在"怎么拿到 logits"上。

### 🔴 2.2 对齐失败没有"排查路径"，弱基础学习者会卡死

手写 `MiniQwen2` 第一次与 HF 对不齐是**必然**，不是意外。规划要求 100% 对齐，却没给"对不齐时怎么办"。建议在 Stage 2.0 讲义里写死一套**逐层二分排查法**：

```
embedding 输出 → 比对 max|Δ|
  → 第 0 层 hidden_state → 比对
    → 第 0 层 attention 输出 → 比对
      → 第 0 层 MLP 输出 → 比对
        → …逐层推进 → 最终 logits
```

**在哪一层第一次出现大误差，bug 就在哪一层。** 这套方法能把"玄学对齐"变成"定位题"，是对弱基础学生最友好的工程训练，也是面试里"你怎么 debug 一个 kernel/模型"的标准答案。

### 🔴 2.3 `stage1_5/` 四课仍未落地（执行缺口）

规划把「讲+例+测」写得很足，但 `my_infra_lab/stage1_5/` 目录至今不存在。**规划的可信度取决于第一站是否真的按自己写的标准执行。** 建议本周先产出第 1、2 课的「讲义 + 示例 + 5 道题 + 答案」，跑通一次"讲练测"闭环，再继续扩写；否则这份路线图会停在"看起来很美"。

### 🔴 2.4 半站 B 塞了三个大主题，半个站装不下

半站 B 同时包含：① 量化数学（Symmetric/Asymmetric、Scale/Zero-Point、Group-wise、GPTQ vs AWQ）、② 多卡 TP/PP 源码精读、③ 在线服务化 + 排队论。**这三块各自都够一个半站**，挤在一起的结果通常是"三样都只看个开头"。

**建议拆分或降级**：量化数学设为**必做半站 B1**；TP/PP 源码导读设为**阅读任务（可延后）**；服务化基础并入第四站（本来就要做 SSE + 压测）。宁可少而深。

### 🟡 2.5 第三站缺少"期望管理"（会打击信心）

PagedAttention 原型用纯 PyTorch 实现"按 block table gather K/V"，**语义正确但一定比连续 KV 版慢**（Python 层索引 + 无法融合）。如果规划不提前说明，学生会误以为"我写错了"。建议在第三站开头明确：

- **本原型只验证"分页语义正确 + 显存零碎片"，不追求速度；**
- **真正的性能来自自定义 Kernel（第四站 Triton 才接触）；**
- Continuous Batching 在本站是**调度器模拟**（可先用假请求、CPU 跑通调度逻辑），是否接真实 `MiniQwen2` 动态批处理设为加分项而非必做项（变长 batch 需要 padding 或 varlen attention，难度陡增）。

### 🟡 2.6 工程可复现性仍缺一环

规划已提"多轮取中位数、标注噪声"，很好；但**环境本身的可复现**没写。建议补：

- `environment.yml` / `uv.lock` 锁版本，并在笔记里记录 `nvidia-smi` + `torch.__version__` + `torch.version.cuda` 的**实机输出**（注意：ch01 笔记里的 `PyTorch 2.15.0+cu132` 仍需实机核对，别凭记忆写）。
- 固定一份 **20 条评测 prompt 集**（含短问答、长文档摘要、代码生成），所有"正确性对齐"和"性能压测"都跑同一份，否则数据不可比。
- 一个统一的 `bench.py`：CLI 参数 + JSON 输出（`input_len/output_len/concurrency/ttft/tpot/p50/p99/peak_vram`），后续所有报告从它出数。
- 每站一个 `pytest` 文件（`BlockManager` 单测、对齐测试），`git commit` 以站为单位。

### 🟡 2.7 12~16 周仍偏乐观，缺"砍线"预案

按新版站点拆：阶段 1.5（2 周）+ 半站 A（1 周）+ 阶段 2.0（2 周）+ 第二站（2 周）+ 第三站（2~3 周）+ 半站 B（1.5 周）+ 第四站（3~4 周）≈ **14~16 周纯 AI Infra**，且不含 408 冲刺期。建议显式写一条 **Core / Stretch 分界**：

- **Core（必须完成，简历底线）**：1.5 → A → 2.0 → 第二站 → 第三站（BlockManager + 调度模拟）→ 第四站（vLLM 压测 + Fused Softmax）。
- **Stretch（有余力再做）**：Triton FlashAttention、TP/PP 源码精读、Prefix Caching、在线服务完整压测。
- **408 冲突时的砍线顺序**：先砍 Stretch，再压缩半站 B，最后才动 2.0/第二站（这两站是承重墙，不能砍）。

### 🟡 2.8 单位口径需统一（小但会累积出错）

第 7 节「Qwen2.5-1.5B 实测 2.88 GB」实为 **2.88 GiB**（= 2944.40 MiB），与带宽 448 **GB/s** 混用会让 Roofline 算错几个百分点。建议全项目统一：**显存用 GiB、带宽用 GB/s**，并在公式旁标注换算式。

---

## 三、Stage 2.0 通关清单（可直接贴进讲义）

这是本轮最有价值的补充：**Qwen2 架构有几个"不看源码必踩"的坑**，我已对照你本地的 [`config.json`](./my_infra_lab/models_cache/models/Qwen--Qwen2.5-1.5B-Instruct/snapshots/master/config.json) 核实：

| 坑点 | 正确值 / 事实 | 漏掉的后果 |
| :--- | :--- | :--- |
| **Q/K/V 有 bias** | Qwen2 的 `q_proj/k_proj/v_proj` **带 bias**（不同于 Llama） | 忘加 bias → logits 全错，最难查的一类 bug |
| **RoPE theta** | `rope_theta = 1000000.0`（1e6，不是 1e4） | 位置编码全错，长文本胡话 |
| **RMSNorm eps** | `rms_norm_eps = 1e-06` | 数值偏差，对齐失败 |
| **滑动窗口** | `use_sliding_window = false`（虽然 `sliding_window=32768`） | 不必实现，但别误加 mask |
| **词嵌入绑定** | `tie_word_embeddings = true`，`lm_head` 与 `embed_tokens` 共权重，safetensors 里可能没有 `lm_head.weight` | 找不到权重 / 重复占显存 |
| **激活函数** | `hidden_act = silu`，MLP = `down(silu(gate(x)) * up(x))` | 写成 ReLU/GELU → 全错 |
| **head_dim** | `hidden_size / num_attention_heads = 1536/12 = 128` | 形状对不上 |
| **GQA 广播** | KV 头 2 → Q 头 12，`repeat_interleave(6)` 或 SDPA `enable_gqa=True` | K/V 维度不匹配 |

**对齐操作流程建议**（写进 DoD 第 3 条）：

1. HF 参考端：`AutoModelForCausalLM.from_pretrained(..., torch_dtype=torch.float32, attn_implementation="eager")`；
2. 同一 prompt，分别取 `model(**inputs).logits` 与 `MiniQwen2(...)`；
3. 先比 embedding，再逐层比 hidden state（见 2.2 二分法），最后比 logits；
4. 通过后再切 bf16，重测一次 top-1 一致率（允许极少数边界翻转，记录并解释）；
5. 显存紧张时，参考模型跑完即 `del` + `torch.cuda.empty_cache()`，或参考端放 CPU（fp32 1.5B 约 6GB，CPU 慢但够用）。

---

## 四、建议保留的"加餐"（有余力再做，不影响主线）

1. **nanoGPT 过拟合小实验（30 分钟）**：在极小的自定义语料上把 `MiniQwen2` 训到能背诵，建立"权重来自训练、loss/反向传播"的直觉——这对回答"量化为什么伤精度""微调是什么"很有用，但**不是推理岗的必修**。
2. **Prefix Caching / Copy-on-Write**：第三站的自然延伸，对应 ch00 的 RadixAttention，面试加分。
3. **Chunked Prefill**：概念 + 一个调度开关的伪代码即可，不必实测。
4. **Speculative Decoding**：读完论文后，可在 `MiniQwen2` 上做一个"n-gram 草稿 + 大模型验证"的玩具版，证明"一次搬运多 token"，性价比很高。

---

## 五、执行层面的最终建议（两周内）

1. **先落地 `stage1_5/` 第 1~2 课**（讲义 + 示例 + 5 题 + 答案），跑通一次讲练测闭环。
2. **写一份 `docs/alignment_spec.md`**：把 2.1 的三层指标、2.2 的逐层二分法、第三节的 8 个 Qwen2 坑点固定下来，作为 Stage 2.0 的施工规范。
3. **建 `environment.yml` + `bench.py` 骨架 + 20 条固定 prompt 集**，为后续所有数据立标准。
4. **拆分半站 B**：量化数学独立；TP/PP 改为阅读清单；服务化并入第四站。
5. **补一条 Core/Stretch 砍线说明**到规划正文，避免 408 冲刺期焦虑。
6. **核对并修正 ch01 的版本号**，统一 GiB/GB 口径。

---

## 六、总评与评分

| 维度 | 首轮 | 本轮 | 说明 |
| :--- | :---: | :---: | :--- |
| 知识全面且精准 | 7.5 | **9.0** | 缺口基本补齐；剩版本号/单位等细节 |
| 自下而上环环相扣 | 6.5 | **9.0** | Transformer、RoPE、Roofline 三级台阶已补，链路闭合 |
| 基础牢固 | 6.5 | **8.0** | DoD 已建；缺对齐操作定义与排查路径，且 stage1_5 未落地 |
| 成果可延续性 | 8.5 | **9.0** | 5 项交付物覆盖引擎/报告/服务/算子/论文，闭环完整 |
| **综合** | **7.3** | **8.8** | 从"优秀的学习计划"进入"可施工的工程蓝图" |

> **一句话**：这一版已经把"该学什么、按什么顺序学、怎么算过关"写清楚了；**现在唯一的风险不在规划，而在执行——第一站的四课题目是否真的写出来、第一次对齐失败时是否有章法。** 把 2.1~2.4 落地，这份规划就可以直接开工，不需要再改第三版。

---

## 附录：首轮问题追踪

首轮报告指出的 6 个 🔴 问题（Transformer 台阶 / RoPE / Roofline / 7B OOM / 正确性测试 / 工程与产出物），本轮**全部在规划正文中得到回应**；12 项 🟡 建议中 10 项已纳入，2 项（stage1_5 落地、ch00 作答）转为执行待办。详见第一节核验表。

*本报告仅评审，不修改原规划与实验代码。*
