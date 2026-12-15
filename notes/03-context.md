<!-- mid -->

# 窗口拉长后，为什么只有几张卡 OOM？

把显存按「模型常驻状态、流水线在途激活、词表输出头峰值与分配器碎片」四笔账拆开算，就能看清为什么长上下文 OOM 总发生在特定的 rank。

## 平均序列长度没变，为什么只有某几张卡先爆了？

进入中训练拉长上下文（如从 4K 扩到 32K / 128K）后，集群监控常呈现极具迷惑性的画面：全集群平均显存利用率只有 72%，却反复在固定几个 rank 触发 `CUDA out of memory`。

核心原因有三个，彼此叠加时会把局部显存峰值瞬间推高 20–40 GiB：

1. **流水线并行（PP）的天然显存不对称**：在标准 1F1B（One-Forward-One-Backward）调度下，最先进入流水线的 Stage 0 必须同时缓存最多 `PP` 个在途微批（in-flight microbatches）的前向激活，直到第一个微批走完整个流水线再反向传回来才开始释放；而最后一个 Stage 只需要缓存 1 个在途微批。**Stage 0 的激活显存天生是末级的 `PP` 倍**。
2. **输出头（LM Head）的 FP32 Logits 巨型临时张量**：反过来，流水线最后一级（`pp_rank == PP - 1`）负责计算 `hidden_states @ vocab_weight.T` 与交叉熵损失。以大词表模型（如 `V = 152,064`）在 `S = 32,768, B = 1` 下为例，如果交叉熵前直接把整段 logits 转为 FP32 落盘：

```text
Logits Peak = 1 × 32,768 × 152,064 × 4 B ≈ 18.56 GiB  （加上反向梯度副本接近 37 GiB）
```

   如果未做 `VocabParallel` 切分或分块融合交叉熵（Chunked / Fused Linear Cross-Entropy），单这一个张量就能直接把末级卡瞬间打穿。
3. **离群长样本导致的平方级工作区与分配器碎片**：即使每微批总 token 数相同，4 条 8K 与 1 条 32K 的计算负载（`Σ L_i²`）相差 4 倍；更致命的是，如果后端因某个非对齐形状意外回退到非 Flash 路径，或变长张量不断切换形状导致 `CUDACachingAllocator` 出现大量 `inactive_split_bytes` 碎片，就会在「监控显示还有 10 GiB 空闲显存」时抛出 OOM。

## 精细显存建模：以 70B 稠密模型为例算清每一笔账

在调整并行策略前，先按公式把单卡显存拆成**静态常驻**和**动态峰值**两部分（记参数量 `Ψ ≈ 70 × 10⁹`，BF16 训练 + FP32 AdamW 主权重）：

| 显存组成部分 | 理论字节公式 | 70B @ TP=8, PP=4, CP=1, DP=32（ZeRO-1）估算 | 关键敏感维度 |
| --- | --- | --- | --- |
| **模型权重（BF16）** | `2Ψ / (TP · PP)` | `140 / 32 ≈ 4.38 GiB` | TP × PP |
| **梯度缓冲（BF16/FP32）** | `(2 or 4)Ψ / (TP · PP)` | `4.38 ~ 8.75 GiB` | TP × PP（ZeRO-2 再除 DP） |
| **优化器状态（FP32 Master+m+v）** | `12Ψ / (TP · PP · DP_zero)` | `840 / (32 × 32) ≈ 0.82 GiB` | ZeRO-1/FSDP 分片度 |
| **单层激活（含 SP + FlashAttn）** | 约 `s·b·h·(10–16) B / TP` | `S=32K, h=8192, TP=8`: 单层约 `0.34–0.54 GiB` | **序列长度 S、在途微批数、是否重计算** |
| **LM Head Logits（未融合）** | `s·b·(V / TP)·4 B` | `V=152K, TP=8`: 约 `2.3 GiB`（若 TP=1 则高达 `18.6 GiB`） | 仅影响 PP 末级，需 Chunked CE |

## 现场取证：建立环形微批日志与内存快照

只看每 60 秒采一次的 Prometheus 平均显存，持续几十毫秒的峰值会被完全抹平。我们在训练循环里对每个 rank 维护最近 16 个微批的环形记录，并在捕获到 `torch.OutOfMemoryError` 时立刻吐出上下文和 PyTorch 内存时间线快照：

```text
# 故障前环形日志字段（每个 rank 独立落盘，开销 < 0.05 ms/microbatch）
step=1420  microbatch=5  dp_rank=11  pp_stage=0  cp_rank=0
max_length=32768  valid_tokens=32768  padded_tokens=32768  sum_len_sq=1.074e9
peak_allocated=71.8 GiB  peak_reserved=78.4 GiB  inactive_split=6.1 GiB  phase=fwd_layer_18
```

```python
# 复现阶段抓取精确到每一行 Python 调用栈的 CUDA 显存分配时间线
torch.cuda.memory._record_memory_history(max_entries=100_000)
try:
    train_step(batch)
except torch.OutOfMemoryError:
    torch.cuda.memory._dump_snapshot(f"oom_rank{rank}_pp{pp_stage}.pickle")
    raise
# 将 pickle 拖入 PyTorch Memory Viz，可直观看到是「阶梯状泄漏」还是「某算子单峰尖刺」
```

## 逐项治理与代价核算

排查时遵循「**先消尖刺与碎片，再做算存折中，最后改并行拓扑**」的顺序，避免盲目拉大 CP 导致无谓的通信暴涨：

1. **先做长度分桶 + Token Budget 约束**：按每微批最大总 token 数和 `Σ L_i²` 上限组批，消除单微批混入离群超长文档导致的尖峰；开启 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 把碎片 `reserved - allocated` 压回 1 GiB 以内。
2. **修复 PP 级间不均衡与 LM Head 尖峰**：
   - 将首尾 stage 少切 1–2 层 Transformer Block，把 Embedding 与 LM Head 的显存和耗时抵消掉（非均匀 PP 切层）。
   - 替换原生 `F.cross_entropy` 为**分块融合线性交叉熵（Fused Chunked Linear Cross-Entropy / Liger Kernel）**，直接把末级 18 GiB+ 的 logits 临时显存降到 < 0.5 GiB。
3. **选择性激活重计算（Selective Activation Checkpointing）**：优先只重计算 `Attention + LayerNorm + GeLU/SwiGLU` 等高显存、低 FLOPs 比例的算子（通常用 ~8%–12% 的计算代价省下 65%+ 的激活显存），不到万不得已不做整层 Full Recomputation（代价约 +30% FLOPs）。
4. **沿序列维引入 Context Parallelism（CP / Ring Attention）**：当单条 64K–256K 序列连 1 个微批都塞不下时，开启 CP 将序列切分到多卡。工程实现上采用 **Zig-Zag 负载均衡切分**——将序列按 `2 × CP` 块切分，Rank `i` 持有第 `i` 块与倒数第 `i` 块（如 CP=4 时 Rank 0 拿 `[块0, 块7]`），确保因果注意力下三角的有效计算量在每个 CP rank 完全均等，并用双缓冲异步重叠 K/V 的 Ring P2P 交换与当前块的 FlashAttention 计算。

### 把并行度调整的账算回全局批量

在本站的 1,024 卡拓扑中，固定 `TP = 8, PP = 4`，将 `CP` 从 `1` 提高到 `4` 后：
- 单卡序列激活峰值按理论比例下降约 4 倍（扣除 Ring K/V 双缓冲开销）。
- 独立数据副本 `DP` 从 `32` 缩减到 `8`。若保持每副本微批大小与全局批量（Global Batch Size）不变，**梯度累积步数（`grad_accum`）必须同步乘以 4**；这同时也会使 1F1B 流水线中的微批数 `M` 增为 4 倍，从而把流水线气泡占比 `(P − 1) / M` 顺带压缩为原来的 1/4。

验收时同时对比三张表：最长序列下的各 PP stage 峰值显存余量（目标 ≥ 10% headroom）、扣除 padding 后的全局有效 token/s，以及短上下文通用验证集是否出现回归。

[在并行分组图中调整 CP](#architecture) · [Megatron Core 上下文并行与 Zig-Zag 切分说明](https://docs.nvidia.com/megatron/parallelism-guide/context-parallel)
