"""
实验 1.1：亲手摸一摸显存与 408 内存连续性
目标：
1. 实测不同精度（FP32 / BF16 / INT8）在 GPU 上的真实显存占用。
2. 理解张量（Tensor）的一维平铺存储、步长（stride）、转置（transpose）与内存连续性（contiguous）。
3. 模拟 KV Cache 追加操作（unsqueeze + torch.cat），观察底层显存重新分配的现象。
"""

import torch


def print_header(title: str) -> None:
    print("\n" + "=" * 65)
    print(f" {title}")
    print("=" * 65)


def lab_1_precision_and_vram() -> None:
    """Section 1: 显存精度实测（FP32 vs BF16 vs INT8）"""
    print_header("实验一：显存精度实测 (1024 x 1024 张量)")

    dtypes = [
        ("FP32 (float32)", torch.float32),
        ("BF16 (bfloat16)", torch.bfloat16),
        ("INT8 (int8)", torch.int8),
    ]

    for name, dtype in dtypes:
        # 清理未被引用的缓存，记录分配前的已用显存
        before_bytes = torch.cuda.memory_allocated()

        # 在 GPU 上创建一个 1024 x 1024（共 1,048,576 个元素）的张量
        tensor = torch.empty((1024, 1024), dtype=dtype, device="cuda")

        after_bytes = torch.cuda.memory_allocated()
        # 计算实际显存增量（单位 MB）
        delta_mb = (after_bytes - before_bytes) / (1024**2)
        # 理论显存大小 = 元素数 * 单元素字节 / (1024^2)
        theory_mb = (tensor.numel() * tensor.element_size()) / (1024**2)

        print(
            f"[{name:16s}] 元素数: {tensor.numel():,} | 单元素字节: {tensor.element_size()} B | "
            f"理论大小: {theory_mb:.2f} MB | 实际显存增量: {delta_mb:.2f} MB"
        )

        # 释放张量，保证下一轮测量干净
        del tensor


def lab_2_memory_layout_and_contiguous() -> None:
    """Section 2: 408 内存连续性与步长（data_ptr, stride, transpose, contiguous）"""
    print_header("实验二：408 内存连续性与步长 (stride & contiguous)")

    # 1. 创建行优先连续存储的 3x4 矩阵
    x = torch.arange(12, device="cuda").view(3, 4)
    print(
        f"[原始 x] shape={tuple(x.shape)} | stride={x.stride()} | "
        f"is_contiguous={x.is_contiguous()} | data_ptr=0x{x.data_ptr():x}"
    )
    print("  说明: stride=(4, 1) 表示向下走 1 行需跳过 4 个元素，向右走 1 列需跳过 1 个元素（与 C 语言二维数组完全一致）。")

    # 2. 转置操作：只改“视图元数据”，不搬运显存！
    y = x.transpose(0, 1)
    print(
        f"\n[转置 y] shape={tuple(y.shape)} | stride={y.stride()} | "
        f"is_contiguous={y.is_contiguous()} | data_ptr=0x{y.data_ptr():x}"
    )
    print(f"  y.data_ptr() == x.data_ptr() ? -> {y.data_ptr() == x.data_ptr()} (零显存拷贝！只交换了 stride 元数据)")

    # 3. 尝试对不连续的 y 使用 view(-1)
    print("\n[测试 y.view(-1)]")
    try:
        _ = y.view(-1)
    except RuntimeError as e:
        print(f"  捕获预期报错 RuntimeError: {e}")
        print("  说明: view() 要求底层物理显存必须连续平铺，否则会拒绝执行。")

    # 4. 调用 contiguous() 触发真正的物理显存拷贝并重排
    z = y.contiguous()
    print(
        f"\n[重排 z] shape={tuple(z.shape)} | stride={z.stride()} | "
        f"is_contiguous={z.is_contiguous()} | data_ptr=0x{z.data_ptr():x}"
    )
    print(f"  z.data_ptr() != y.data_ptr() ? -> {z.data_ptr() != y.data_ptr()} (触发了真实的显存搬家！)")
    z_flat = z.view(-1)
    print(f"  z.view(-1) 成功! shape={tuple(z_flat.shape)}, 前6个元素={z_flat[:6].tolist()}")


def lab_3_mock_kv_cache_append() -> None:
    """Section 3: AI Infra 高频操作模拟 KV Cache 追加（unsqueeze + torch.cat）"""
    print_header("实验三：模拟 KV Cache 拼接 (unsqueeze + torch.cat)")

    # 模拟历史 Key Cache: [batch=1, kv_heads=4, seq_len=3, head_dim=8]
    k_cache = torch.zeros((1, 4, 3, 8), dtype=torch.bfloat16, device="cuda")

    # 模拟 Decode 阶段刚刚算出的第 4 个新 Token 的 K 向量: [batch=1, kv_heads=4, head_dim=8]
    k_step = torch.ones((1, 4, 8), dtype=torch.bfloat16, device="cuda")

    # 在第 2 维 (seq_len 维) 插入长度为 1 的维度，使其与 k_cache 维度对齐
    k_new = k_step.unsqueeze(2)

    # 沿着 seq_len 维度 (dim=2) 将新 Token 的 K 拼接到历史缓存末尾
    k_cache_next = torch.cat([k_cache, k_new], dim=2)

    print(f"[拼接前 k_cache]      shape={tuple(k_cache.shape)} | data_ptr=0x{k_cache.data_ptr():x}")
    print(f"[单步新 k_step]       shape={tuple(k_step.shape)}")
    print(f"[升维后 k_new]        shape={tuple(k_new.shape)} (via unsqueeze(2))")
    print(f"[拼接后 k_cache_next] shape={tuple(k_cache_next.shape)} | data_ptr=0x{k_cache_next.data_ptr():x}")
    print(
        f"\n  地址是否改变? -> {k_cache_next.data_ptr() != k_cache.data_ptr()}"
        "\n  Infra 伏笔: 每次 torch.cat 都会申请一块全新的大显存并把旧数据完整拷贝过去！\n"
        "  序列越长，反复拷贝的开销越大——这就是真实推理引擎需要预分配或 PagedAttention 分页显存池的原因。"
    )


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("未检测到可用 CUDA GPU，请检查 ai-infra 环境与显卡驱动！")

    print(f"当前运行设备: {torch.cuda.get_device_name(0)}")
    print(f"PyTorch 版本: {torch.__version__} | CUDA 版本: {torch.version.cuda}")

    lab_1_precision_and_vram()
    lab_2_memory_layout_and_contiguous()
    lab_3_mock_kv_cache_append()


if __name__ == "__main__":
    main()
