<!-- post lag -->

# 采样吞吐提高了，策略为什么越来越旧？

给每条轨迹绑定「生成时的精确权重版本」与「逐 token 行为对数概率」，把异步队列滞后、长度筛选偏差与训推引擎数值差异彻底拆开治理。

## 为什么「加并发提吞吐」会把在线 RL 训崩？

在统一后训练框架（GRPO / PPO / 异步在线 RL）中，为了不让高昂的训练卡空等推理采样，通常会把 **Rollout 采样端（vLLM / SGLang）、Verifier 评分池、Replay 队列、Learner 训练端（Megatron / FSDP）** 拆成异步流水线。

但上线后最常见的翻车现象是：采样吞吐翻倍、GPU 利用率拉满到 90%+，**KL 散度却突然发散、裁剪比例（clip fraction）冲破 35%，最终奖励不升反降**。问题往往出在一个极易忽略的细节——轨迹没有在**生成启动瞬间**绑定不可变的 `policy_version`。如果只在出队时读取采样器当前的最新版本号，漫长的长思维链（CoT）解码耗时与队列积压时间就会被彻底抹平，让 `v8` 策略生成的过期轨迹伪装成 `v12` 混入梯度更新。

下面的简化实验假设学习器已更新到 `v12`，且每条回答生成期间权重冻结。切换不同的最大允许版本差（staleness bound），观察哪些轨迹会被保留。

<!-- demo -->

## 把「策略漂移」拆成两条完全正交的排障路径

在线 RL 训练不稳定，绝不能笼统归咎于「off-policy 太严重」。必须同时采集两条正交信号：

```text
# 1. 异步队列与生成滞后（Staleness）
policy_lag       = learner_version_at_consume - rollout_policy_version
queue_wait_ms    = dequeue_ts - enqueue_ts
decode_ms        = rollout_end_ts - rollout_start_ts

# 2. 同版本训推引擎数值偏差（Train-Inference Mismatch）
logp_gap[t]      = logp_learner(y_t | x, y_<t; θ_v) - logp_rollout(y_t | x, y_<t; θ_v)
imp_ratio_drift  = exp(logp_gap[t])   # 理想值必须严格贴近 1.000
```

| 诊断维度 | 异常指标特征 | 底层根因 | 工程根治方案 |
| --- | --- | --- | --- |
| **路径 A：真实队列滞后** | `policy_lag` p95 持续攀升，且 `queue_wait_ms >> decode_ms` | 采样端无背压持续灌入 Replay Buffer，消费速度跟不上生产速度 | 把无界队列改为**基于信用额度（Credit-Based）的有界队列**，按 `in_flight + queued <= K * batch_size` 施加背压 |
| **路径 B：长回答被系统性绞杀** | `policy_lag` 仅在高长度分桶（> 8K token）超标；开启版本过滤后平均输出长度断崖下跌 | 16K 思维链解码耗时是 1K 回答的 12 倍，期间 Learner 已走完 3–4 轮更新，**硬丢弃旧轨迹等同于专门过滤困难推理题** | 按长度分桶分配并发配额；支持 **Partial Rollout（半程暂停 + 权重热更新 + 携带分段版本号续跑）** |
| **路径 C：同版本训推偏差** | 强制同步 `policy_lag == 0`，但 `|logp_gap[t]|` 仍高达 `0.05 ~ 0.4`，`exp(gap)` 出现极端离群值 | 推理端用了 FP8 KV Cache / FlashInfer / 融合采样核，训练端用 BF16 FlashAttention；或温度/top-p 截断后未按同一分布重归一化 | 用固定权重+固定 token 序列做**零滞后逐 token 打分对账**；在重要性采样中对 `logp_rollout` 施加 truncated IS / TIS 校正 |

## 关键实现细节：权重热同步与零滞后对账测试

### 1. 权重发布必须走「版本屏障 + 显式加载确认」

不要靠共享文件系统轮询最新 checkpoint 路径来切换采样权重（磁盘同步延迟和缓存不一致会导致不同 Rollout 副本混用新旧两版权重）。主流高性能做法是通过 **NCCL Broadcast / CUDA IPC 权重桶直传**，并严格执行发布状态机：

1. Learner 完成第 `v` 步更新，在内部标记 `published_version = v`，向所有 Rollout Worker 发送轻量级权重同步 RPC（支持全量分桶或增量更新）。
2. Rollout 端在当前 decoding step 边界暂停新请求进入，通过独立的 Weight-Sync NCCL 组接收权重张量并就地覆盖推理引擎显存；若采用 Partial Rollout，对暂停中的在途请求写入 `segment_boundary = (pos, old_v -> new_v)`。
3. 所有 Rollout Worker 返回 `ACK(version=v, weight_checksum)` 后，调度器才将版本标记为 `ACTIVE`，并更新统计指标。

### 2. 强制上线门禁：零滞后 `logp` 对账脚本

只要修改了推理引擎版本、量化格式、分词器或聊天模板，必须先跑通下面这条离线一致性检验：

```python
def verify_train_infer_logp_parity(learner, rollout_engine, golden_prompts, tol_p99=1.5e-2):
    """在完全相同的权重版本 θ_v 下，校验推理采样 logp 与训练重算 logp 的偏差分布。"""
    # 1. 确认双方权重指纹一致
    assert learner.weight_sha256() == rollout_engine.weight_sha256()

    gaps = []
    for prompt_ids in golden_prompts:
        # 2. 推理端生成回答，同时返回采样分布定义下的 behavior_logp（含 temperature / top_p）
        traj = rollout_engine.generate_with_logp(prompt_ids, temperature=1.0, top_p=1.0)
        # 3. 训练端拿完全相同的 prompt_ids + response_ids + position_ids 做前向重算
        train_logp = learner.compute_token_logp(traj.prompt_ids, traj.response_ids, temperature=1.0)
        diff = (train_logp - traj.behavior_logp).abs()
        gaps.append(diff)

    all_gaps = torch.cat(gaps)
    p50, p99, max_gap = torch.quantile(all_gaps, torch.tensor([0.5, 0.99, 1.0])).tolist()
    print(f"[Parity] logp |train - rollout|: p50={p50:.4e}, p99={p99:.4e}, max={max_gap:.4e}")
    assert p99 < tol_p99, "训推同版本 logp 存在系统性偏差！先排查 KV 精度、内核与掩码，勿急着调 staleness 阈值。"
```

## 限制滞后时的工程取舍与验收看板

收紧最大允许版本差（如从 `lag <= 4` 压到 `lag <= 1`）必然以**有效样本丢弃率上升或 GPU 利用率轻微回落**为代价。验收不能只盯「每秒采样 token 数」，而要看真正进入梯度更新的**有效训练产出（Effective Learner Goodput）**以及四项联动指标：

- **轨迹新鲜度分布**：消费时刻 `policy_lag` 的 p50 / p95，以及因超时或过旧被丢弃的轨迹占总生成的比例。
- **长度无偏性校验**：对比「所有生成完成轨迹」与「最终进入梯度更新轨迹」的长度分位数（p50 / p90 / p99），确保长思维链没有被 staleness filter 悄悄清洗掉。
- **重要性采样健康度**：`mean(|ρ_t - 1|)`、PPO/GRPO `clip_fraction` 以及 `KL(π_behavior || π_train)` 是否保持平滑可控。
- **真实评测曲线**：固定评测集上的 pass@1、平均推理步长、格式合规率与奖励黑客（reward hacking）抽检。

> 版本号仅用于准入控制与滞后观测，**绝不能替代行为策略概率 `behavior_logp`**。凡是含重要性采样的算法，轨迹落盘时必须同时保存与采样规则完全一致的逐 token `behavior_logp` 与有效响应掩码。

延伸阅读：[verl 对 Rollout 偏差与重要性采样校正的工程说明](https://verl.readthedocs.io/en/latest/algo/rollout_corr.html)
