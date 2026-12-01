"""
实验 1.3：第一次推理与 TTFT / TPOT / 显存峰值实测
目标：
1. 直观看到 Tokenizer 如何把人类文字编码为 Token ID，又如何逐个解码回文字。
2. 学会在 GPU 推理中正确使用 Warmup（预热）与 torch.cuda.synchronize()（同步计时）。
3. 实测不同输入长度（100 vs 1500 vs 3500 Tokens）下，TTFT、TPOT 与峰值显存的真实变化规律。
"""

import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.generation.streamers import BaseStreamer

MODEL_DIR = (
    r"e:\Python\PycharmProjects\self-llm\my_infra_lab\models_cache\models"
    r"\Qwen--Qwen2.5-1.5B-Instruct\snapshots\master"
)


def print_header(title: str) -> None:
    print("\n" + "=" * 75)
    print(f" {title}")
    print("=" * 75)


class TimingStreamer(BaseStreamer):
    """
    轻量级计时 Streamer：
    transformers.generate() 会在推理前先把输入 prompt 喂给 put()，
    随后每 Decode 生成 1 个新 Token 就调用一次 put()，结束时调用 end()。
    """

    def __init__(self) -> None:
        self.has_received_prompt = False
        self.start_time = 0.0
        self.first_token_time = 0.0
        self.end_time = 0.0
        self.num_generated = 0

    def reset_and_start(self) -> None:
        self.has_received_prompt = False
        self.first_token_time = 0.0
        self.end_time = 0.0
        self.num_generated = 0
        # 计时前必须同步 GPU，确保之前异步队列里的操作已经全部完成
        torch.cuda.synchronize()
        self.start_time = time.perf_counter()

    def put(self, value: torch.Tensor) -> None:
        """ 重写 BaseStreamer.put()，在继承中会自动调用，在每次生成新 Token 时计数与计时 """
        # 第一次 put() 收到的是输入 prompt 本身，跳过不计入生成阶段
        if not self.has_received_prompt:
            self.has_received_prompt = True
            return

        # 收到第 1 个真正生成的 Token 时，同步 GPU 并记录首字时刻
        if self.num_generated == 0:
            torch.cuda.synchronize()
            self.first_token_time = time.perf_counter()

        self.num_generated += 1

    def end(self) -> None:
        """ 重写 BaseStreamer.end()，类继承中会自动调用，在生成结束时计时 """
        torch.cuda.synchronize()
        self.end_time = time.perf_counter()

    def summary(self) -> dict:
        ttft_ms = (self.first_token_time - self.start_time) * 1000.0
        decode_steps = max(1, self.num_generated - 1)
        decode_total_ms = (self.end_time - self.first_token_time) * 1000.0
        tpot_ms = decode_total_ms / decode_steps
        decode_speed = 1000.0 / tpot_ms if tpot_ms > 0 else 0.0
        return {
            "num_generated": self.num_generated,
            "ttft_ms": ttft_ms,
            "tpot_ms": tpot_ms,
            "decode_speed": decode_speed,
        }


def part_1_tokenizer_xray(tokenizer: AutoTokenizer) -> None:
    """Part 1: Tokenizer 编解码透视"""
    print_header("步骤一：Tokenizer 编解码透视")
    text = "请用一句话解释操作系统的分页机制。"
    # 直接调用 tokenizer.encode() 得到 Token ID 序列
    token_ids = tokenizer.encode(text, add_special_tokens=False)

    print(f"原始中文文本 : {text}")
    print(f"切分 Token 数: {len(token_ids)} 个")
    print(f"Token ID 序列: {token_ids}")
    print("\n[逐个 Token ID 解码对照]")
    for idx, tid in enumerate(token_ids):
        piece = tokenizer.decode([tid])
        print(f"  第 {idx:2d} 个 -> ID={tid:6d} -> {repr(piece)}")


def load_model_and_warmup(model_dir: str, tokenizer: AutoTokenizer):
    """加载模型并做一次短预热（Warmup），消除首次编译/CUDA初始化抖动"""
    print_header("步骤二：加载模型到 RTX 5060 Ti 并进行 CUDA Warmup")

    # 兼容不同版本 transformers：新版（4.56+/5.x）推荐使用 dtype=，旧版使用 torch_dtype=
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_dir, dtype=torch.bfloat16, device_map="cuda"
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_dir, torch_dtype=torch.bfloat16, device_map="cuda"
        )
    # .eval() 需要在模型加载后调用，确保模型处于推理模式
    model.eval()

    # 计算静态权重显存基准（Weight VRAM），即模型加载后占用的显存大小
    weight_vram_mb = torch.cuda.memory_allocated() / (1024**2)
    print(f"静态权重显存基准 (Weight VRAM): {weight_vram_mb:.2f} MB")

    # Warmup：先空跑 8 个 Token，让 GPU 分配好算子工作区（cuBLAS workspace 等）
    warm_inputs = tokenizer("你好", return_tensors="pt").to("cuda")
    # torch.no_grad() 在这个缩进块里只做前向推理，不要记录计算图，也不要为反向传播保留中间梯度信息（No Gradients）
    with torch.no_grad():
        # _ = ...是为了避免生成结果被打印出来，直接丢弃返回值
        _ = model.generate(
            **warm_inputs,  # 在函数传参前加两个星号 **，表示将字典 warm_inputs 中的键值对作为关键字参数传递给函数 generate()，相当于展开字典。
            max_new_tokens=8,
            do_sample=False,    # 贪心解码，不使用采样
        )
    torch.cuda.synchronize()
    print("CUDA Warmup 预热完成！\n")
    return model, weight_vram_mb


def part_2_first_chat(
    model: AutoModelForCausalLM, tokenizer: AutoTokenizer, weight_vram_mb: float
) -> None:
    """Part 2: 第一次真实对话与计时"""
    print_header("步骤三：第一次真实对话与性能画像")

    messages = [{"role": "user", "content": "请用两三句话通俗解释什么是操作系统的虚拟内存分页机制。"}]
    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt_text, return_tensors="pt").to("cuda")
    input_len = inputs["input_ids"].shape[1]

    # 使用 TimingStreamer 计时器来测量 TTFT、TPOT 和生成速度
    streamer = TimingStreamer()
    # 清理显存缓存
    torch.cuda.empty_cache()
    # 把 GPU 的峰值显存统计重置为 0，方便后续测量本次推理的峰值显存占用
    torch.cuda.reset_peak_memory_stats()

    streamer.reset_and_start()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=64,
            do_sample=False,
            streamer=streamer,
        )

    # 获取计时器统计数据
    stats = streamer.summary()
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024**2)
    # 获取模型输出的 Token ID 序列，并解码为文本
    reply_ids = outputs[0, input_len:]
    reply_text = tokenizer.decode(reply_ids, skip_special_tokens=True)

    print(f"输入长度: {input_len} tokens | 输出长度: {stats['num_generated']} tokens")
    print(f"模型回答:\n{reply_text}\n")
    print(
        f"[实测性能] TTFT = {stats['ttft_ms']:.2f} ms | "
        f"TPOT = {stats['tpot_ms']:.2f} ms/tok ({stats['decode_speed']:.1f} tok/s) | "
        f"Peak VRAM = {peak_vram_mb:.2f} MB (额外增量 {peak_vram_mb - weight_vram_mb:.2f} MB)"
    )


def part_3_prompt_length_stress_test(
    model: AutoModelForCausalLM, tokenizer: AutoTokenizer, weight_vram_mb: float
) -> None:
    """Part 3: Prompt 长度压力对比（100 vs 1500 vs 3500 Tokens）"""
    print_header("步骤四：Prompt 长度压力测试 (100 vs 1500 vs 3500 Tokens)")

    base_sentence = (
        "操作系统通过将逻辑地址空间划分为固定大小的页，并将物理内存划分为同样大小的页框，"
        "利用页表实现离散映射，从而彻底消除外部碎片并提升内存利用率。"
    )
    # 构造足够长的 token 序列，再按需切片成精确的 100 / 1500 / 3500 长度
    long_text = base_sentence * 120
    full_ids = tokenizer.encode(long_text, add_special_tokens=False)

    target_lengths = [100, 1500, 3500]
    streamer = TimingStreamer()

    print(
        f"{'Input':>7s} | {'Output':>6s} | {'TTFT (ms)':>10s} | "
        f"{'TPOT (ms)':>10s} | {'Speed (tok/s)':>13s} | "
        f"{'Peak VRAM (MB)':>14s} | {'Extra (MB)':>10s}"
    )
    print("-" * 86)

    for length in target_lengths:
        input_ids = torch.tensor([full_ids[:length]], dtype=torch.long, device="cuda")
        attention_mask = torch.ones_like(input_ids)

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        streamer.reset_and_start()
        with torch.no_grad():
            _ = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=64,
                min_new_tokens=64,
                do_sample=False,
                streamer=streamer,
            )

        stats = streamer.summary()
        peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
        extra_mb = peak_mb - weight_vram_mb

        print(
            f"{length:7d} | {stats['num_generated']:6d} | "
            f"{stats['ttft_ms']:10.2f} | {stats['tpot_ms']:10.2f} | "
            f"{stats['decode_speed']:13.1f} | {peak_mb:14.2f} | {extra_mb:10.2f}"
        )


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("未检测到可用 CUDA GPU，请检查 ai-infra 环境与显卡驱动！")

    print(f"当前运行设备: {torch.cuda.get_device_name(0)}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

    part_1_tokenizer_xray(tokenizer)
    model, weight_vram_mb = load_model_and_warmup(MODEL_DIR, tokenizer)
    part_2_first_chat(model, tokenizer, weight_vram_mb)
    part_3_prompt_length_stress_test(model, tokenizer, weight_vram_mb)


if __name__ == "__main__":
    main()
