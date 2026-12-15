<!-- pre -->

# 显存还剩 15 GB，为什么先 OOM 或触发 NCCL Watchdog？

拆开 PyTorch CUDACachingAllocator 的段分裂碎片与异步通信流 `record_stream` 生命周期缺陷，切断「单卡分配重试阻塞 → 集合通信超时雪崩」的连锁故障。

## 监控还有十几 GB 余量，作业却直接被 Watchdog 强杀

在千卡长跑作业里，有一类极难复现的幽灵故障：报错日志里最显眼的往往是 `[Rank 214] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=84219, OpType=ALLREDUCE) ran for 600000 milliseconds`，仿佛是交换机丢包或网线松了；但去翻报错前几秒的同组其他卡日志，却发现 **Rank 511 既没死机也没断网，只是显存水位停在 64 GiB / 80 GiB，随后突然抛出一句 `CUDA out of memory` 或卡死在内存分配上**。

这两件事其实是同一根导火索：

1. **段分裂碎片（Caching Allocator Fragmentation）**：PyTorch 默认的内存池以固定大小的 CUDA segment 向驱动申请大块显存，再切分成小 block 分配给张量。当变长微批、动态激活、临时通信桶交替申请不同尺寸的大张量时，内存池里充斥着大量互不相邻的空闲碎片（`reserved_bytes` 接近 79 GiB，但 `allocated_bytes` 只有 64 GiB）。
2. **`cudaMalloc` 同步清空缓存触发非对称长停顿**：一旦某个 2 GiB 连续大张量找不到足够大的空闲 block，PyTorch 会触发 `retry_alloc`——先在**全局同步所有 CUDA Stream** 后尝试释放未使用的缓存块，再重新向驱动申请。单卡这一步阻塞可能长达数百毫秒甚至数秒；如果恰好处于集合通信窗口，或者此时另一张卡已经进入 `ncclAllReduce`，极端情况下还会引发流依赖环路，直接把整个千卡任务拖进 10 分钟 Watchdog 超时。
3. **异步通信流上的 `record_stream` 隐患**：在手写 ZeRO / FSDP / 异构通信重叠时，如果计算流生产的张量直接交给通信流做 `all_reduce`，却忘了调用 `tensor.record_stream(comm_stream)`，计算流提前释放该张量后，CachingAllocator 会立刻把同一块显存复用给下一个算子，造成**静默数据踩踏（梯度变脏）**；反过来，如果对超大临时激活滥用 `record_stream`，在高频异步入队下会让内存块长时间无法被回收，导致 `reserved` 水位呈阶梯状持续上涨直至 OOM。

## 现场诊断：一眼区分「真泄漏」「碎片」与「通信死锁」

遇到疑似显存或 Watchdog 故障时，第一时间拉取三个关键诊断截面：

| 诊断指标 / 堆栈特征 | 真实显存泄漏 | 分配器碎片 / 重试雪崩 | 真实通信死锁 / 丢包 |
| --- | --- | --- | --- |
| `allocated_bytes.all.current` | 跨步单调阶梯上涨 | 稳定周期波动 | 冻结在最后一步 |
| `reserved - allocated` 与 `inactive_split_bytes` | 较小且稳定 | **高达 8–20 GiB**，`num_alloc_retries > 0` | 无异常增长 |
| `TORCH_NCCL_DUMP` Flight Recorder | 仅单卡抛出 OOM 后退出 | 单卡停在 `alloc` / `free`，其余同组卡全卡在同一个 `SeqNum` | 两批 rank 停在**不同的 `SeqNum` 或不同的通信组顺序** |
| CPU 堆栈（`py-spy dump` / `eu-stack`） | 正常推进直至崩溃 | 卡在 `CUDACachingAllocator::malloc` → `cudaDeviceSynchronize` | 全组卡在 `ncclCommGetAsyncError` 或 `poll()` |

```python
# 每 50 步轻量采集一次分配器健康度（纯主机统计，零 GPU 同步开销）
def log_allocator_health(step: int, rank: int):
    stats = torch.cuda.memory_stats()
    alloc_gb = stats["allocated_bytes.all.current"] / 1024**3
    resv_gb = stats["reserved_bytes.all.current"] / 1024**3
    inactive_gb = stats["inactive_split_bytes.all.current"] / 1024**3
    retries = stats["num_alloc_retries"]
    if retries > 0 or inactive_gb > 4.0:
        logger.warning(
            f"[AllocAlert] step={step} rank={rank} "
            f"alloc={alloc_gb:.2f}GiB resv={resv_gb:.2f}GiB "
            f"frag={inactive_gb:.2f}GiB retries={retries}"
        )
```

## 工程根治方案：四道硬防线

### 1. 开启 CUDA 虚拟内存可扩展段（Expandable Segments）

在 CUDA 11.4+ / PyTorch 2.1+ 环境下，这是治理变长训练碎片最立竿见影的开关——底层改用 CUDA Virtual Memory Management (`cuMemCreate` / `cuMemMap`)，把不连续的物理显存页映射成连续的虚拟地址空间，大幅消除 `inactive_split_bytes` 和 `num_alloc_retries`：

```bash
# 生产千卡推荐基线（需在 import torch 之前生效）
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,garbage_collection_threshold:0.8"
```

### 2. 用预分配静态通信桶替代每步动态拼接

不要在反向钩子里每次 `torch.cat(grads)` 临时申请几百 MB 的新显存块来做 `AllReduce` / `ReduceScatter`。借鉴 Megatron / DeepSpeed 的 `DistributedDataParallel` 做法：
- 在初始化阶段按反向就绪顺序一次性分配**静态连续梯度缓冲区（Flat Contiguous Grad Buffer）**，每个参数的 `.grad` 直接作为该连续缓冲区的零拷贝 view（`buffer[offset : offset + numel].view_as(param)`）。
- 通信流直接对静态切片发起 `reduce_scatter_tensor`，**彻底零动态分配、零 `record_stream` 回收抖动**。

### 3. 精确控制跨流生命周期：事件屏障优于无脑 `record_stream`

对于必须跨计算流与通信流交接的动态激活（如 PP P2P 或 CP Ring K/V 块），尽量使用**固定容量的双缓冲环形池（Double-Buffered Ring Pool）**配合显式 `cudaEvent` 握手：

```python
# 正确的显式双缓冲同步模式：无动态 malloc，无 record_stream 延迟回收堆积
send_event.record(compute_stream)          # 1. 计算流写完当前块，打下就绪事件
comm_stream.wait_event(send_event)         # 2. 通信流等待该事件后才发起异步发送
work = dist.isend(send_buf, dst=peer)      # 3. 仅在通信流上读取 send_buf
# 4. 下一轮复用 send_buf 前，必须等待本轮通信完成事件（而非直接覆盖）
work.wait()                                # 或在 GPU 侧 wait_event(comm_done_event)
```

### 4. 把 Watchdog 超时从「盲等 10 分钟」变成「秒级定位现场」

- 将 `TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC` 与 `TORCH_NCCL_ENABLE_MONITORING=1` 配合使用，同时打开 `TORCH_NCCL_DUMP_ON_TIMEOUT=1` 和 `TORCH_NCCL_TRACE_BUFFER_SIZE=2000`。
- 一旦某个 rank 因 OOM 或 `SIGSEGV` 异常退出，协调层（TorchElastic / 调度 Agent）应在 5 秒内向同作业其余进程发送中止信号并归档故障前 10 秒的分配器统计与 Flight Recorder JSON，避免其余 1,023 张卡在屏障上干等 10 分钟浪费上万卡秒算力。

验收标准：在 48 小时连续变长中训练压测中，全集群所有 rank 的 `num_alloc_retries == 0`、`inactive_split_bytes < 1.5 GiB`，且人工注入单卡 OOM 时，作业能在 30 秒内完成干净收敛与自动拉起恢复。
