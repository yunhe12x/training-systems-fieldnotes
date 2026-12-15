<!-- mid mask -->

# 多篇文档打包后，下一篇能看到上一篇吗？

通过单变量差分回放、内核元数据审计与 RoPE 位置校验，彻底杜绝序列打包（Sequence Packing）中的跨文档注意力泄漏与边界监督污染。

## 为什么「打包提高利用率」常常悄悄毁掉模型？

在预训练的中后期和长上下文指令微调中，如果把长度参差不齐的样本直接 Pad 到 8K/32K，padding 占比常常高达 35%–60%，大量 Tensor Core 算力被浪费在无效 token 上。工程上几乎都会引入 **Sequence Packing（无填充变长拼接）**，将多篇独立文档紧凑塞进一条定长张量。

如果目标是连续语料建模，跨文档上下文有时是刻意允许的；但对于**多轮对话 SFT、代码仓库独立样本、或者评测隔离场景**，工程契约是极其严格的：**拼接后的文档 B 在每一个位置上的前向 logits 与反向梯度，必须与文档 B 单独运行时保持数值等价**。

下面的交互矩阵把 3 个 token 的文档 A 和 2 个 token 的文档 B 拼成同一条序列。纵轴是发出 Query 的 token，横轴是可读取的 Key。切换「连续因果」与「分段隔离」，观察 B1 和 B2 到底能不能看到 A。

<!-- demo -->

## 生产环境中最隐蔽的四类 Packing 失效模式

很多团队以为「用了 FlashAttention 就自动隔离了」，但实战中下面四类 Bug 反复出现，且**全部不会报错、loss 照常平滑下降**：

| 失效模式 | 底层触发机理 | 隐蔽症状 |
| --- | --- | --- |
| **1. `cu_seqlens` 未真正传进内核** | DataLoader 构造了 `cu_seqlens`，但经过某层 Wrapper（如 `torch.compile` 分支、SDPA fallback 或未对齐 `int32` dtype）被静默丢弃，退化成普通全局因果掩码 | 吞吐很高、无异常，但文档 B 首部 token 困惑度异常偏低，模型在推理单条样本时表现明显掉点 |
| **2. RoPE 位置编码未按文档重置** | 注意力确实隔离了 A 和 B，但旋转位置编码仍按 `arange(0, packed_len)` 计算，导致 B1 拿到的是 `pos = 4096` 而非 `pos = 0` | 长短混合打包时，短样本被迫在高频衰减的远端位置区间学习，推理从 `pos = 0` 开始时分布失配 |
| **3. 跨文档边界的 Next-Token 损失污染** | `labels` 直接由 `input_ids` 整体左移 1 位生成，导致文档 A 的最后一个 token（`A_end`）被强迫预测文档 B 的第一个 token（`B_start`） | 在无关系的文档拼接处产生巨大伪梯度（高交叉熵噪声），持续拉偏 EOS 预测概率 |
| **4. 打包 + Context Parallelism 偏移错位** | CP 把拼接后的长序列切到多张卡上，如果直接按局部 slice 重算边界而未维护全局文档段映射，跨 CP 边界的文档会被错误截断或拼到邻近文档上 | 仅在开启 `CP > 1` 且单篇文档横跨两张卡时出现精度漂移 |

## 单变量差分测试：10 行代码抓出任何跨文档泄漏

不要靠肉眼查配置文件，直接写一个**零容忍的自动化回归测试**放进每一次模型/内核提交的 CI 门禁：

```python
@torch.no_grad()
def assert_packing_isolation(model, doc_a1, doc_a2, doc_b, device="cuda"):
    """
    差分不变量检验：
    1) 替换前序文档 A1 -> A2（等长），文档 B 的 logits 必须完全不受影响；
    2) 打包后的文档 B 与独立运行的文档 B，在相同位置编号下 logits 误差必须在内核噪声容限内。
    """
    model.eval()  # 关闭 dropout，消除随机性

    # 1. 独立运行 doc_b 获取黄金参考（Golden Reference）
    pos_b = torch.arange(len(doc_b), device=device)
    cu_b = torch.tensor([0, len(doc_b)], dtype=torch.int32, device=device)
    logits_solo = model(doc_b, position_ids=pos_b, cu_seqlens=cu_b, max_seqlen=len(doc_b))

    # 2. 分别与两篇完全不同的等长前序文档 A1 / A2 打包
    def run_packed(doc_a):
        ids = torch.cat([doc_a, doc_b])
        pos = torch.cat([torch.arange(len(doc_a), device=device), pos_b])
        cu = torch.tensor([0, len(doc_a), len(doc_a) + len(doc_b)], dtype=torch.int32, device=device)
        out = model(ids, position_ids=pos, cu_seqlens=cu, max_seqlen=max(len(doc_a), len(doc_b)))
        return out[len(doc_a):]  # 仅取出属于 doc_b 的区间

    logits_after_a1 = run_packed(doc_a1)
    logits_after_a2 = run_packed(doc_a2)

    # 先查跨文档干扰（A1 vs A2）：若超阈，说明注意力掩码或 cu_seqlens 泄漏！
    cross_diff = (logits_after_a1 - logits_after_a2).abs().max().item()
    assert cross_diff < 1e-5, f"检测到跨文档注意力泄漏! max_diff={cross_diff:.3e}"

    # 再查打包 vs 独立等价性：若 cross_diff≈0 但 solo_diff 大，查 RoPE/padding/变长内核分派！
    solo_diff = (logits_after_a1 - logits_solo).abs().max().item()
    tol = 1e-4 if logits_solo.dtype == torch.float32 else 2e-2  # BF16 留出归约舍入容差
    assert solo_diff < tol, f"打包与独立运行不等价! solo_diff={solo_diff:.3e}"
```

**两个断言把排障路径切得一清二楚**：
- `cross_diff` 超标 → **必然是注意力边界泄漏**（`cu_seqlens` 未消费、FlexAttention `BlockMask` 构造错、或 4D mask 极性写反）。
- `cross_diff == 0` 但 `solo_diff` 超标 → 文档间确实没互相看见，问题一定出在 **RoPE `position_ids` 未重置、BatchNorm/RMSNorm 误跨样本规约、或变长/定长内核走了不同的算子实现**。

## 修复与上线必须锁死的三个接口契约

1. **注意力接口**：
   - FlashAttention 变长入口 `flash_attn_varlen_func` 必须显式传入 `torch.int32`、连续内存的 `cu_seqlens_q` / `cu_seqlens_k` 以及精确的 `max_seqlen_q` / `max_seqlen_k`。示例中的 `cu_seqlens = [0, 3, 5]` 末尾值必须等于打包后总 token 数（含尾部 pad 段时需单独成段并在 loss 屏蔽）。
   - 若使用 PyTorch `flex_attention`，必须以 `document_id[q_idx] == document_id[kv_idx] & (q_idx >= kv_idx)` 编译 `BlockMask`，禁止用 `O(S²)` 稠密 4D float mask 在长窗口下硬扛（32K 序列单张 4D mask 就会吃掉数 GiB 显存）。
2. **位置编码接口**：
   - 将 `position_ids` 作为显式张量贯穿 DataLoader → Embedding → 每层 RoPE，严禁在 Attention 内部偷懒用 `torch.arange(seq_len)` 覆盖外部传入的 `position_ids`。
   - 核对 RoPE 预计算缓存（`cos_cached / sin_cached`）是按 `position_ids` 索引 gather，而非按序列下标切片。
3. **监督损失接口**：
   - 打包器在每篇文档的第一个 token 位置（除需要预测的序列内位置外）将前驱跨界预测的 `label` 显式置为 `-100`（`IGNORE_INDEX`），确保永远不计算 `P(B1 | A_end)` 的交叉熵。
   - 梯度反向测试同样必须纳入回归集：对 `doc_b` 施加固定上游梯度 `d_logits_b`（其余位置置 0），检查 `d_embedding[doc_a]` 必须严格为全 0！

把四类极端边界样本固定写入 CI：**长度为 1 的单 token 文档、恰好填满 max_seqlen 无尾部 pad 的序列、带尾部填充段（dummy pad segment）的序列、以及横跨 `CP > 1` 边界的打包文档**。

参考：[Megatron Bridge 的序列打包实现](https://docs.nvidia.com/nemo/megatron-bridge/latest/training/packed-sequences.html) · [FlashAttention Varlen 接口规范](https://github.com/Dao-AILab/flash-attention)
