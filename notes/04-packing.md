<!-- mid mask -->

# 文档打包后，下一篇能看到上一篇吗？

先只改文档 A，检查 B 的输出，再单独核对 A 末尾到底在预测哪个目标。两项检查能发现不同类型的边界错误。

## 五个 token，两种训练目标

将两篇文档拼成 [A1, A2, A3, B1, B2]。如果本来就按连续语料流训练，允许看到前文可以是设计选择。这里讨论另一种目标，A 和 B 应当与分别送入模型时等价。

只加一个分隔符，因果掩码仍允许 B 的两个位置访问 A 的三个位置。下面六条跨文档连接，代表六对可能发生依赖的查询和键。

<!-- demo -->

切换到分段隔离后，A 内部有 6 对可见位置，B 内部有 3 对。合计从 15 对变成 9 对。即使这一步完全正确，训练目标仍可能跨过两篇文档的边界。

## 三份索引要一起过一遍

```text
输入位置         0    1    2    3    4
输入 token      A1   A2   A3   B1   B2
文档内位置       0    1    2    0    1
已移位目标      A2   A3    ×   B2    ×
```

- **注意力边界。** 变长接口的累计长度 `cu_seqlens = [0, 3, 5]`，最长文档 3。核对实际执行分支收到的 dtype、位置、有效总长和分段数。只在组批器里打印正确的数组，不能证明编译分支或回退实现用到了它。
- **位置约定。** 如果参考训练从每篇的 0 开始，打包路径先按同样的位置回放。标准 RoPE 下，同一篇内所有位置一起平移可保留相对相位。仅看到位置没有重置，还不足以断言发生了跨文档依赖。需要考虑模型的位置方案、长序列缩放和舍入误差。
- **损失边界。** 表里已经完成因果移位，所以屏蔽的是 A3 对应的预测。若模型内部会再移位，传入的未移位 labels 应屏蔽 B1 这个目标。漏一次或多移一次，都会改变监督集合。

## 两个对照，分别回答两个问题

先在相同精度、相同形状下关闭 dropout，重复运行同一输入，测出本来就存在的数值差异。以下是测试伪代码，`forward` 返回每个位置的 logits，`atol` 和 `rtol` 来自参考路径及业务容差。

```python
packed = forward([A, B], isolated=True)
changed = forward([A_same_length_but_different, B], isolated=True)
single = forward([B], isolated=True)
tail = slice(len(A), len(A) + len(B))

# A 内容改变，B 仍应保持稳定
torch.testing.assert_close(packed[tail], changed[tail],
                           atol=atol, rtol=rtol)
# 去掉整个前缀，B 也应接近独立执行
torch.testing.assert_close(packed[tail], single,
                           atol=atol, rtol=rtol)
```

第一个断言失败，优先检查 B 是否还能访问 A，或是否有跨样本共享的计算。故意换成连续因果掩码再试一次，确认测试输入确实能激发差异。若错误实现也能过，换多组前缀并检查中间层。

只有第二个失败，检查绝对位置、形状相关内核、padding、长上下文缩放与 CP 分块映射。若两项都通过，再比较打包损失总和与两篇独立损失总和，并核对有效分母都是 3。只比平均值可能同时漏掉多算的损失和多算的分母。

## 为什么单卡过了，切到多卡又错？

设 CP 在 A2 后切开。第二张卡拿到的第一个位置是 A3，它仍属于文档 A。把本地第一个位置直接当作新文档起点，会丢掉前半篇。若使用首尾对称切块，同一设备上的两个片段甚至不相邻。

保留从全局文档、文档内偏移到本地位置的映射。先用一个短样本还原各 rank 的可见性和监督目标，和单卡比较。随后覆盖单 token 文档、满窗、带尾部填充、跨 CP 边界四类输入。填充方式需按后端约定表示，不参与损失。

语义对齐后，再在同一语料和目标数下比较有效目标/s、峰值显存与回退次数。若只看到 padding 减少，却因回退内核使步时上升，应重新评估打包长度和内核支持范围。

[FlashAttention 变长接口](https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/flash_attn_interface.py) · [Megatron Bridge 的 SFT 打包示例](https://docs.nvidia.com/nemo/megatron-bridge/latest/training/packed-sequences.html) · [核对目标与梯度](systems/training-101.html#gradient)
