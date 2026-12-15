<!-- pre timeline -->

# 集体通信变慢，究竟是谁在等谁？

先把同一步里各 rank 的 CUDA 时间线对齐到微秒级，剥离「到达屏障前的空等」与「真实网络传输」，再沿着数据、主机、算力与 RoCE/IB 链路逐层收敛。

## 一次极易看反的 All-Reduce 长尾

在千卡预训练的监控面板上，如果某个 rank 的 `ncclKernel_AllReduce_RING_LL` 或 `ReduceScatter` 持续时间突然从 22 ms 飙升到 70 ms，最容易犯的错误是顺着「通信最慢」把那张卡判为故障机。

恰恰相反，**最早算完反向、率先进入集合通信内核的卡，往往记录到最长的通信耗时**。NCCL 的 Ring/Tree 内核启动后，会在 GPU SM 上持续轮询前驱 rank 通过 NVLink 或 RDMA Proxy 线程写回的就绪标志位（flag polling）。在 `torch.profiler` 和 Nsight Systems 里，这段纯粹的空等与真正的字节搬运混在同一个 CUDA kernel span 里，表面看全是「通信变慢」。

下面的简化模型用同一个同步点对齐四个 rank。四张卡的计算时间完全一致，仅 Rank 2 存在输入就绪延迟。切换到「预取就绪」模式，观察真正消失的是哪一段。

<!-- demo -->

## 根因分类：千卡集群中常见的六类真实 Straggler

对齐时间线后，如果确认是「某个 rank 晚到同步点」而非「全组同步到达但传输变慢」，实战中 90% 的慢卡落在以下六类（按排查成本由低到高排列）：

| 异常层级 | 典型现场表现 | 核心诊断命令 / 观测指标 | 根治手段与工程防线 |
| --- | --- | --- | --- |
| **Python GC 抖动** | 周期性单步毛刺（每 50–200 步出现一次 40–150 ms 尖峰），且随机出现在不同 rank | `gc.callbacks` 打点统计 `phase="start"/"stop"` 持续时间；Nsight 中出现 CPU 侧长时间无 `cudaLaunchKernel` 空白 | 训练初始化显式 `gc.disable()`，按固定步数（如每 500 步）在所有 rank 同步执行 `gc.collect(1)` |
| **数据加载 / 解码长尾** | `batch_ready_ts` 落后，但 GPU 计算耗时正常；常伴随某台机器 CPU `iowait` 或单核 100% | `iostat -xz 1`、`py-spy top --pid <worker>`、按分片记录 `fetch_ms / decode_ms / h2d_ms` | 按解压后字节与图片/长文解码成本加权派单；限制 `num_workers` 并绑定 NUMA 核 |
| **GPU 降频 / 功耗限频** | 特定单卡前向与反向 GEMM 耗时整体拉长 12%–35%，且跨步持续存在 | `nvidia-smi -q -d CLOCK,PERFORMANCE,POWER` 检查 `SW Thermal Slowdown` / `HW Power Brake`；`dcgmi diag -r 2` | 纳入作业启动门禁，对 `SM Clock < 额定频 95%` 或 ECC Retired Pages 增长的节点自动隔离 |
| **PCIe / NVLink 链路降级** | H2D 或机内 TP 通信耗时翻倍，但计算内核正常 | `nvidia-smi nvlink -s`、`lspci -vv -s <bdf> \| grep LnkSta`（核对是否从 `32GT/s x16` 跌落到 `16GT/s` 或 `x8`） | 节点自检脚本校验 `LnkSta == LnkCap` 与 NVLink Active 计数，异常即踢出调度池 |
| **RoCE / IB 网络拥塞** | 所有 rank 几乎同时到达同步点，但跨机 `busbw` 集体腰斩，伴随偶发重传 | `ethtool -S <nic> \| grep -E "pause\|ecn\|crc\|disc"`、`rdma statistic show`、`ibqueryerrors` | 检查 PFC 暂停帧风暴、ECN 水位阈值、QP 并发数（`NCCL_IB_QPS_PER_CONNECTION`）与双轨 Rail-Optimized 路由 |
| **CUDACachingAllocator 重试** | 某 rank 在特定长序列微批触发 `cudaMalloc` 重试与块整理，单次阻塞 30–200 ms | `torch.cuda.memory_stats()["num_alloc_retries"]` 与 `num_ooms` 计数增长 | 开启 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`，并按序列长度分桶稳定显存水位 |

## 四步定位协议：从现象收敛到单变量证据

### 1. 用 Flight Recorder 与 CUDA Event 锁定真实晚到者

不要用 `time.perf_counter()` 直接包裹异步 `dist.all_reduce()`——CPU 侧仅记录内核入队时间（通常 < 50 µs），完全反映不了 GPU 等待。也不要在生产热路径随意插 `torch.cuda.synchronize()`，它会直接打断 CPU/GPU 流水线并掩盖真实的通信重叠问题。

标准做法是开启 PyTorch NCCL Flight Recorder，并用非阻塞的 CUDA Event 在最后一个反向梯度就绪时与通信完成时打点：

```bash
# 作业启动环境变量：零额外同步开销，保留最近 2000 条集合通信环形轨迹
export TORCH_NCCL_TRACE_BUFFER_SIZE=2000
export TORCH_NCCL_DUMP_ON_TIMEOUT=1
export TORCH_NCCL_DEBUG_INFO_TEMP_FILE=/var/log/nccl_trace/rank_
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export CUDA_DEVICE_MAX_CONNECTIONS=1  # 避免 TP 通信内核与 GEMM 在同一硬件队列发生误串行
```

```python
# 在通信流与计算流之间用非阻塞 CUDA Event 拆分「到达延迟」与「内核耗时」
class CollectiveProbe:
    def __init__(self, group_name: str):
        self.group_name = group_name
        self.pending = []

    def mark_before_comm(self, step: int, seq: int, stream: torch.cuda.Stream):
        e_ready = torch.cuda.Event(enable_timing=True)
        e_done = torch.cuda.Event(enable_timing=True)
        e_ready.record(stream)
        return e_ready, e_done

    def finalize_step(self):
        # 仅在每 N 步的优化器边界（已存在隐式同步点）统一读取，避免破坏流水线
        records = []
        for step, seq, e_ready, e_done in self.pending:
            if e_done.query():
                records.append((step, seq, e_ready.elapsed_time(e_done)))
        self.pending.clear()
        return records
```

跨机比对事件绝对时间戳前，先检查 NTP / PTP 同步偏移（`chronyc tracking`）。当跨机时钟误差超过 2 ms 时，放弃绝对时间戳对齐，改为比较各 rank 自身的局部区间：`(前向开始 → 反向最后一个算子完成)` 与 `(进入集合通信 → 通信完成)`。

### 2. 用 Nsight Systems 检查三连时刻

对疑似慢卡和同组最早到达卡各抓 3 个稳定步的 profile（跳过前 10 步编译和内存池预热）：

```bash
nsys profile \
  --trace=cuda,nvtx,osrt,cudnn,cublas \
  --cuda-memory-usage=true \
  --capture-range=cudaProfilerApi \
  --stop-on-range-end=true \
  -o trace_rank${RANK} \
  python train.py --profile-steps 20,23
```

在时间线上对齐三个时刻：
- **T1（上一个计算依赖完成）**：通信流上的 `cudaStreamWaitEvent` 解除阻塞的时刻。
- **T2（通信流真正启动）**：`ncclKernel_*` 在 GPU 硬件队列开始执行的时刻。若 `T2 - T1` 显著偏大，说明 GPU SM 被前序长内核占满（缺少 `CUDA_DEVICE_MAX_CONNECTIONS=1` 或高优先级流抢占失败）。
- **T3（通信完成）**：若所有 rank 的 `T1` 彼此偏差不超过 1 ms，但 `T3 - T2` 仍然远高于理论值，才真正进入网络层排查。

### 3. 固定输入隔离实验（Synthetic Tensor Replay）

固定序列形状、并行拓扑、精度、梯度累积步数与随机数种子，把真实 DataLoader 替换为常驻显存的合成批次连续跑 50 步：
- 若 step p99 尾部瞬间收窄、最晚到达者与中位数差距回到 < 1.5 ms，故障 100% 落在**主机数据面**（对象存储抖动、解码不均、H2D 锁页缓冲不足或 NUMA 跨节点拷贝）。
- 若合成输入下依然慢，直接运行同节点组合的 `all_reduce_perf` 核对链路有效带宽（`busbw`）：

```bash
# 按真实梯度桶尺寸（例如 64MB ~ 512MB）扫频，对照理论上限
# Ring AllReduce 折算公式：busbw = algbw * 2 * (N - 1) / N
mpirun -np 16 -H hostA:8,hostB:8 \
  -x NCCL_DEBUG=INFO -x NCCL_IB_HCA=mlx5_0,mlx5_1,mlx5_2,mlx5_3 \
  ./build/all_reduce_perf -b 8M -e 512M -f 2 -g 1 -d bfloat16 -n 50
```

### 4. 验收口径与防回归门禁

修复后不能只看「预取队列变满」或「单次通信均值下降」，必须按同一份固定数据快照和有效 token 总数，在 500 步以上稳定窗口核对以下指标：

- **步时分布**：`step_time p50 / p95 / p99` 以及 `p99 / p50` 抖动比（千卡稳态目标通常压在 `≤ 1.08`）。
- **有效产出**：扣除 padding 后的全局 `effective tokens/s` 与 MFU（Model FLOPs Utilization）。
- **资源边界**：主机常驻内存峰值（RSS）、页锁定内存（Pinned Memory）占比、NIC 重传率与 GPU 温度/频率下限。

> 文中交互实验采用构造的屏障模型来演示「早到者等最久」的因果反转。真实的 NCCL Ring/Tree 与 ZeRO/FSDP 梯度桶采用分块流水线（chunked pipelining）并与反向计算重叠，不能用两条粗粒度时间线直接相减估算网络物理带宽。

延伸阅读：[Megatron-LM 的大规模并行训练与通信取舍](https://arxiv.org/abs/2104.04473) · [PyTorch NCCL Flight Recorder 文档](https://docs.pytorch.org/docs/stable/distributed.html)
