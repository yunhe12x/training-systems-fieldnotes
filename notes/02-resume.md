<!-- pre -->

# 断点恢复后，为什么同一批样本又出现了？

把优化器提交边界、逻辑数据游标、异步预取队列和打包器残余缓冲彻底解耦，让模型权重与数据进度永远处于同一个原子代次。

## 权重能正常加载，数据流却悄悄漂移了

千卡预训练平均每隔十几个小时就会遇到一次硬件故障或抢占重启。最隐蔽的事故不是「加载 checkpoint 报错」，而是**训练顺利恢复、loss 曲线肉眼无明显尖刺，但事后审计发现部分语料被重复训练了两遍，另一些长尾分片被永久跳过**。

根本原因在于：训练循环、数据预取器和分布式存储各自按不同的时钟推进：

1. **读取游标 ≠ 消费游标**：假设第 100 次参数更新（`global_step = 100`）完成时，某 DP 副本恰好消费了逻辑槽位 1–400 的样本。为了隐藏 I/O 延迟，DataLoader 配置了 `num_workers=4, prefetch_factor=4`，后台进程早已读到第 416 条并塞进了内存队列。如果 checkpoint 直接序列化底层文件读取偏移（416），恢复后 401–416 这 16 条样本将人间蒸发。
2. **多进程 IterableDataset 重复遍历**：PyTorch 中如果仅按 `dp_rank` 切分语料流而漏掉了 `torch.utils.data.get_worker_info()` 的二级切分，同一节点内的 4 个 worker 会各自独立从头读同一份分片，恢复后重复倍率进一步放大。
3. **序列打包器的半满缓冲区（Packer Residual Buffer）**：中长上下文预训练通常把多篇文档拼成定长窗口。第 100 步提交时，打包器里可能还攒着半条文档（例如 3,100 个 token，等待下一篇拼满 8,192）。如果只存了文档 ID 而没存打包残余或精确切片偏移，恢复后第一个微批就会发生长度和内容错位。
4. **异步持久化竞态（Async Checkpoint Corruption）**：为了不阻塞 GPU，很多平台把参数和状态异步拷贝到主机内存再刷盘。如果还没拷贝完 `optimizer.state` 就启动了第 101 步 `optimizer.step()`，落盘的其实是「第 100 步权重 + 半个第 101 步动量」的撕裂快照。

```text
正确消费边界（step=100 提交点）:
  已参与更新: ... [397] [398] [399] [400]  |  待消费: [401] [402] [403] ...
                                           ^
  后台预取队列已读入（未参与梯度更新）:       | [401..416]  <- 崩溃后必须丢弃并重放

错误按读取游标恢复: ... 399 400 | [漏掉 401..416] | 417 418 419 ...
错误按 epoch 恢复: ... 399 400 | [重放 001..400] | 401 402 ...
```

## 最小确定性对账实验：先用单调样本 ID 抓第一次偏离

排查数据恢复问题时，千万不要直接看真实语料的 loss 曲线（随机梯度噪声会掩盖 1% 的样本错位）。在 CI 和上线门禁中，用一套**确定性 ID 对账测试**验证：

- 把语料替换成带唯一单调 `sample_id` 的合成流，固定全局种子与 `torch.use_deterministic_algorithms(True)`（小规模单节点验证）。
- **路径 A（连续路径）**：从 step 0 连续跑到 step 200，每步记录每个 `dp_rank` 消费的 `(step, microbatch, sample_ids[], valid_tokens, lr, loss, grad_norm)`。
- **路径 B（中断恢复路径）**：在 step 100 落盘并强制 `SIGKILL` 退出，换新进程从 step 100 恢复并跑到 step 200。
- **逐位比对**：在 step 101–200 之间，任何一条 `sample_id` 顺序不一致、`valid_tokens` 不同，或 `lr` / `grad_norm` 出现超出浮点归约噪声的跳变，直接定位第一个偏离的微批。

## 工程设计：把一次 Checkpoint 定义为三层边界的原子事务

### 1. 更新边界（Training State Snapshot）

只在 `optimizer.step()` 完成、`optimizer.zero_grad()` 清空累积梯度之后截取快照。状态清单必须一次打包完整，缺一不可：

```python
# 完整的 Stateful Checkpoint 契约（配合 PyTorch DCP 使用）
checkpoint_state = {
    "meta": {
        "schema_version": "ckpt.v3",
        "global_step": global_step,
        "consumed_tokens": total_valid_tokens,  # 扣除 padding 的真实有效 token
        "parallel_topology": {"tp": tp, "cp": cp, "pp": pp, "dp": dp},
    },
    "model": ModelState(model),                 # DCP 自动按 FSDP/TP/PP 分片元数据存储
    "optimizer": OptimizerState(model, optim),  # FP32 master weights + exp_avg + exp_avg_sq
    "lr_scheduler": scheduler.state_dict(),
    "grad_scaler": scaler.state_dict() if use_fp16 else None,
    "fp8_amax_history": fp8_state if use_fp8 else None,  # 延迟缩放历史，遗漏会导致恢复后首步溢出
    "rng": {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state(),  # 每个 rank 独立保存，防止 dropout 退化
    },
    "data_cursor": dataloader.state_dict(),     # 精确到已消费槽位，绝非预取偏移
}
```

### 2. 数据边界（Consumer-Driven Deterministic Cursor）

数据进度不向后台预取器询问「你读到哪了」，而是由训练主循环在消费完每个微批时**显式签收（Ack）**该微批携带的逻辑位置元数据：

| 持久化字段 | 作用与工程约束 |
| --- | --- |
| `snapshot_id` & `manifest_sha256` | 锁定数据快照与分片列表，防止底层对象被静默覆盖后游标指向错位 |
| `mix_seed` & `window_id` | 复现多语料配比与无放回打乱序列（使用基于 Feistel/Philox 的 O(1) 置换，无需把十亿级索引表存入 checkpoint） |
| `dp_rank` / `worker_id` 消费水位 | 每个 `(dp_rank, worker_id)` 独立记录 `last_committed_slot`，恢复时所有后台预取器直接 `seek(last_committed_slot + 1)` |
| `packer_state` | 保存未凑满窗口的残余 `(sample_id, token_offset)`，或约定每个更新步边界对齐打包窗口（可避免序列化大段原始 token） |

### 3. 提交边界（Two-Phase Atomic Publish + Copy-on-Write）

- **两阶段发布**：所有 rank 先写入临时目录 `ckpt_step_00100.staging/`；全部写入并调用 `fsync` 完成后，Rank 0 校验所有分片数量、字节大小与 CRC32C/XXH3 校验和，再把最终清单文件原子写入（本地/并行文件系统用 `os.rename`，对象存储用条件写入 `latest_committed.json`）。恢复调度器只认已发布的清单，彻底忽略任何 `.staging` 残骸。
- **异步写盘防撕裂**：使用 `torch.distributed.checkpoint.async_save` 时，必须在 GPU→Pinned Host 同步拷贝（Staging Phase）完成后，才放行主训练线程进入第 `step + 1` 步的 `optimizer.step()`；后台线程仅负责把已冻结的 CPU 内存块异步刷往并行文件系统或对象存储，并通过信号量限制最多 1 个在途后台落盘，防止主机内存被持续积压打爆。

## 弹性扩缩容：DP 数量改变后怎么验？

真实千卡训练经常在挂掉 1 台 8 卡节点且无备机时，需要把 `DP = 32` 缩成 `DP = 31`（或 `DP = 16` + 翻倍梯度累积）继续跑。此时简单的「按 rank 恢复本地游标」会直接失效：

1. **统一回收到全局序列**：把旧拓扑下各 `dp_rank` 的已消费区间归并为一个全局已消费集合（或全局水位 `global_slot_cursor` + 少量空洞列表），按新 `DP_new` 重新切片分配剩余逻辑槽位。
2. **维持全局有效批量**：若 `DP` 减半，则把 `grad_accum_steps` 翻倍，确保 `GBS = micro_batch × grad_accum × DP` 不变，避免 AdamW 有效噪声尺度与学习率不匹配。
3. **验证重分片正确性**：PyTorch DCP 在 `load()` 阶段能自动重切 FSDP/DDP/TP 权重与优化器分片，但数据采样器的逻辑覆盖必须通过独立断言校验——对恢复前后合并的样本集合检查：**无重复（Duplicate = 0）、无遗漏（Missing = 0）、各语料源有效 token 占比偏差 < 0.1%**。

延伸阅读：[PyTorch DCP 分布式检查点与重分片](https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html) · [PyTorch StatefulDataLoader 与多 Worker 数据切分](https://docs.pytorch.org/docs/stable/data.html)
