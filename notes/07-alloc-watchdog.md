<!-- pre -->

# 显存看似还有余量，为什么先报了 NCCL 超时？

把第一个分配失败和最后一个成功的集合通信放在同一张表里。先确认哪个 rank 停止推进，再区分容量不足、缓存碎片和跨流复用。

## 监控里“还剩 15 GB”指什么？

假设一个变长微批到来后，某个 rank 停在临时张量分配，其余成员随后报告 Watchdog 超时。先保存同一进程组中各 rank 最后提交和完成的集合通信序号、操作类型、失败调用请求的字节数和时间。超时只说明在规定时间内没有完成，不能告诉我们是谁先停了。

这里用一组构造数字纠正一个容易看错的量。假设某进程在 PyTorch 原生缓存分配器里保留了 70 GiB，其中活跃张量占 55 GiB。两者差 15 GiB。如果这些空间分散在带有活跃邻居的许多小块里，手头仍可能没有一块能直接满足 2 GiB 请求的空间。

但这还不足以解释 OOM。如果设备还有足够可申请的显存，分配器可能再取得新段。进一步核对设备可用量、调用发生时刻、其他驻留工作和 PyTorch 分配器之外的内存。某些 NCCL 缓冲不会出现在 [PyTorch 内存快照](https://docs.pytorch.org/docs/2.15/torch_cuda_memory.html)里。

## 同一个超时，四种不同的先兆

| 最先观察到的变化 | 下一次回放怎么改 | 若不符合预期 |
| --- | --- | --- |
| 对齐到每步同一位置，活跃张量持续增加 | 固定形状，缩短保留输出或历史指标的生命周期 | 若活跃量稳定，别急着称为显存泄漏 |
| 活跃量反复回落，分裂后不可释放的字节和重试数增加 | 固定同一批长度，只改到达顺序 | 若不同顺序都在同一尺寸失败，重算真实峰值 |
| 开通信重叠时才出错 | 保留同一算法，显式保护缓冲生命周期 | 若仍错，核对生产完成与消费开始的依赖 |
| 内存平稳，组内操作次序或尺寸不同 | 固定批次，逐组核对操作签名和条件分支 | 若签名一致，继续查成员晚到与真正的传输延迟 |

在每个 rank 同一逻辑边界读计数器。记录增量才能分辨这次慢步和数小时前的重试。以下假设使用原生分配器，其他后端的部分统计项可能没有可比含义。

```python
import torch

def sample(device):
    s = torch.cuda.memory_stats(device)
    return {
        "live": s["allocated_bytes.all.current"],
        "pool": s["reserved_bytes.all.current"],
        "split": s["inactive_split_bytes.all.current"],
        "retry": s["num_alloc_retries"],
        "oom": s["num_ooms"],
    }

# before 和 after 是同一进程、同一设备的相邻快照
def retried(before, after):
    return after["retry"] - before["retry"]
```

[重试计数](https://docs.pytorch.org/docs/2.15/generated/torch.cuda.memory.memory_stats.html)增加表示底层分配失败后刷新缓存并重试。它本身没有给出暂停时长。把它与主机分配调用、GPU 空白段和同组其他成员的等待对齐，才能判断重试是否挡住了训练。

## 同一块显存有两种不同的依赖

计算流生产张量，另一条流读它。消费者要等数据准备好，分配器还要知道最后一次使用何时结束。下面用一次读操作替代通信，单独演示这两件事。

```python
# x 已在当前流中写入，side 是同设备的另一条流
def reduce_on_side(x, side):
    producer = torch.cuda.current_stream(x.device)
    side.wait_stream(producer)
    with torch.cuda.stream(side):
        y = x.sum()
        x.record_stream(side)
    return y  # 结果仍属于 side，调用方在使用前建立依赖
```

`wait_stream` 让随后提交的工作等待生产流此前的工作。`record_stream` 让分配器知道另一条流还可能使用这块存储。若调用方改回生产流消费 y，还要等 side 的结果，并保护 y 在新流上的生命周期。

若是手工管理的静态通信桶，分配器不会替应用阻止原地覆写。给每个槽位记录最后消费完成事件，下一次写入前核对。静态桶能减少变长申请，也会增加常驻量。只有在同一输入回放里看见收益，才值得承担这部分成本。

## 从最小改动开始恢复

若问题跟形状顺序走，先分桶，再单独试验可扩展段。若峰值本来就超限，优先处理输出头或激活。若某个 rank 已异常退出，按作业策略保全首个错误和同组进度，从可恢复的完整代次重启。盲目延长 Watchdog 会延后看见相同的失败。

复测要回到原始的变长顺序与并发负载。对比最坏微批、重试增量、活跃与保留峰值、通信暴露时间和步时分布。还要验证重叠开启后张量与参考实现一致，故障重启没有跳过训练数据。

[PyTorch CUDA 流与分配器](https://docs.pytorch.org/docs/2.15/notes/cuda.html) · [长窗口显存预算](#note/context) · [断点恢复对账](#note/resume)
