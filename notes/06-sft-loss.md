<!-- post -->

# SFT 损失下降，模型却在复述问题

把聊天模板渲染后的每个 token ID、因果移位方向、掩码边界和多卡有效分母摊到同一张校验表里，才能确认模型真正在学「回答」而不是背诵提示词。

## 为什么 Loss 降得很漂亮，评测却满屏复述与截断失控？

监督微调（SFT）最容易出现「指标假繁荣」：训练 loss 从 2.1 平滑跌到 0.35，没有任何报错，一到人工抽检却发现模型要么把用户问题原样复述一遍，要么说完答案不停下、继续自言自语编造下一轮 `User:` 对话。

这类事故几乎全出在 **Tokenization、Label Masking、Causal Shift 与 Multi-Rank Loss Reduction** 四个接缝处的微米级错位：

1. **提示词被意外算进了 Loss**：模板匹配函数用字符串查找定位 `assistant\n` 边界时，因为 BPE/SentencePiece 把前导换行符或空格合并进了前一个 token（例如 `\n` 和 `<|im_start|>` 的切分在不同上下文下不等价），导致正则/子串匹配失败，整条样本回退成了全序列计算损失。长提示词占了 85% token，于是 loss 曲线主要反映「模型把系统提示词背熟了」。
2. **双重因果移位（Double-Shift Bug）**：数据管线提前把 `labels` 手动左移了一位，送进模型后 `ForCausalLM` 内部又执行了一次 `shift_logits = logits[..., :-1, :]` 与 `shift_labels = labels[..., 1:]`。结果每个回答的**第一个关键 token 永远被跳过**，或者所有目标都错位 1 格。
3. **停止符（EOS / `<|im_end|>`）被误标为 `-100`**：只给回答正文打了监督标签，漏掉了紧跟其后的角色结束 token。模型从未学过「何时停止」，推理时一直吐字直到撞上 `max_new_tokens`。
4. **全空监督样本引发 `0 / 0 = NaN`**：某条长问题经过 `max_seq_len` 截断后，回答部分完全落在窗口外，整条样本的 `labels` 全是 `-100`。若直接送进 `F.cross_entropy(..., reduction="mean")`，PyTorch 会返回 `NaN`，一次反向传播就污染整张卡的梯度与 AdamW 动量！

## 把单条样本摊开到 Token ID 级审计

永远不要只打印拼接前的原始 JSON 字符串。在数据管线出口写一个可视化审计器，把最终喂给模型的 `(pos, input_id, decoded_piece, label_id, supervised)` 逐位打印：

```text
# 假设模型内部执行一次标准因果移位（位置 t 的 hidden state 预测位置 t+1 的 label）
pos | input_id | piece            | label_id | 参与损失 | 预测语义
----+----------+------------------+----------+----------+---------------------------
  0 |  151644  | <|im_start|>     |     -100 |   否     | -
  1 |     872  | user             |     -100 |   否     | -
  2 |     198  | \n               |     -100 |   否     | -
  3 |      17  | 2+2=?            |     -100 |   否     | -
  4 |  151645  | <|im_end|>       |     -100 |   否     | -
  5 |     198  | \n               |     -100 |   否     | -
  6 |  151644  | <|im_start|>     |     -100 |   否     | -
  7 |   77091  | assistant        |     -100 |   否     | -
  8 |     198  | \n               |     -100 |   否     | <- 位置 8 的输出预测位置 9 ("4")
  9 |      19  | 4                |       19 |   是     | <- 位置 9 的输出预测位置 10 (<|im_end|>)
 10 |  151645  | <|im_end|>       |   151645 |   是     | 必须为 True，否则模型学不会停止！
 11 |     198  | \n               |     -100 |   否     | 轮次外换行，不强制预测
```

**工程铁律**：构造 `labels` 时，严禁对整段已渲染文本做二次字符串搜索。应当**按消息轮次（Turn-by-Turn）分别 tokenize 并在拼接 token ID 列表的同时同步构造 mask**，从根源消除 BPE 跨边界合并导致的错位。

## 两条 5 秒钟就能推翻猜测的单元测试

### 测试 1：扰动不变性与手算交叉熵核对

```python
def test_sft_mask_and_shift_invariance(loss_fn):
    """
    1) 仅扰动被忽略位置对应的预测 logits，loss 必须比特级不变；
    2) 手算有效目标位置的均值交叉熵，必须与训练器 loss_fn 完全一致。
    """
    logits = torch.randn(1, 12, 1000, dtype=torch.float64, requires_grad=True)
    labels = torch.tensor([[-100, -100, -100, -100, -100, -100, -100, -100, -100, 19, 42, -100]])

    base_loss = loss_fn(logits, labels)

    # 仅篡改不参与预测有效标签的 logits 位置（例如 pos 0..7 和 pos 10..11）
    perturbed = logits.detach().clone()
    perturbed[:, :8, :] += 100.0   # 若此处改变导致 loss 变化，说明 prompt 漏进了监督！
    perturbed[:, 10:, :] += 100.0  # 若 pos=10 改变导致 loss 变化，说明移位方向错了！
    assert torch.allclose(base_loss, loss_fn(perturbed, labels), atol=0, rtol=0)

    # 精确手算：pos=8 预测 label[9]=19，pos=9 预测 label[10]=42
    ce_8 = F.cross_entropy(logits[:, 8, :], labels[:, 9])
    ce_9 = F.cross_entropy(logits[:, 9, :], labels[:, 10])
    assert torch.allclose(base_loss, 0.5 * (ce_8 + ce_9), atol=1e-12)
```

### 测试 2：多卡 DDP / 梯度累积下的「分母加权偏差」修复

这是一个在开源微调框架中反复出现过的经典隐蔽 Bug：**当不同 DP rank 或不同累积微批里的有效回答长度差异很大时（例如 Rank 0 回答长 900 token，Rank 1 回答长 100 token），如果每个微批各自做 `mean` 再由 DDP/累积取算术平均，短回答里每个 token 获得的梯度权重是长回答的 9 倍！**

设数据并行组大小为 `D`，梯度累积步数为 `G`，全局单步有效 token 总数为 `T_global = Σ_{d,g} T_{d,g}`：

```text
错误写法（先局部平均再算术平均）: L_wrong = (1 / (D·G)) · Σ_{d,g} [ (Σ_{t ∈ V_{d,g}} loss_t) / T_{d,g} ]
正确写法（全局逐 token 精确加权）: L_exact = [ Σ_{d,g} Σ_{t ∈ V_{d,g}} loss_t ] / T_global
```

在 PyTorch DDP（默认对各 rank 梯度执行 `ALLREDUCE_AVG`，即除以 `D`）下，为了得到严格等价于单卡大 batch 的全局逐 token 平均梯度，需要预先对本更新步内所有微批的有效 token 总数做一次轻量级标量 `all_reduce`，并在反传时乘以补偿系数 `D`：

```python
# 1. 在整个梯度累积窗口内先汇总全局有效监督 token 总数（单个 int64 标量，耗时 < 0.1 ms）
local_valid_tokens = sum((mb["labels"][:, 1:] != -100).sum() for mb in microbatches)
global_valid_tokens = local_valid_tokens.clone()
dist.all_reduce(global_valid_tokens, op=dist.ReduceOp.SUM, group=dp_group)

# 2. 对每个微批使用 reduction="sum"，乘以 dp_world_size 抵消 DDP 默认的 1/D 缩放
dp_size = dist.get_world_size(dp_group)
for mb in microbatches:
    logits = model(mb["input_ids"])
    loss_sum = F.cross_entropy(
        logits[:, :-1, :].reshape(-1, vocab_size),
        mb["labels"][:, 1:].reshape(-1),
        ignore_index=-100,
        reduction="sum",
    )
    # 若某微批被截断后有效标签为 0，loss_sum=0，不会产生 0/0 NaN！
    scaled_loss = loss_sum * (dp_size / global_valid_tokens.clamp_min(1))
    scaled_loss.backward()
```

## 上线验收清单

- **单卡 vs 多卡梯度等价性**：把完全相同的一批变长多轮样本分别交给 1 卡（`grad_accum=8`）与 8 卡（`DP=8, grad_accum=1`）执行一次反传，检查合并后的参数梯度余弦相似度 `> 0.99999`、相对误差处于 BF16/FP32 归约容差内。
- **边界样本覆盖率**：在预处理报表里强制输出四项统计——`zero_valid_label_dropped`（截断导致无有效标签被过滤的条数）、`eos_supervised_ratio`（带终止符监督的比例，应为 100%）、多轮对话中各轮次平均有效 token 数、以及单批过拟合测试（16 条样本 30 步内 loss 降到 `< 0.05` 且推理生成 100% 复现目标回答并精准停止）。
- **训推模板同一份代码**：验证完训练侧掩码后，若评测仍出现复述，立即对比推理服务与训练管线的 `apply_chat_template` 产物（逐 token ID 比对 `prompt_ids`），并检查 `stop_token_ids` 是否漏配了 `<|im_end|>` / `<|eot_id|>`。
