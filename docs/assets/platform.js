const links = {
  fabric: ['异构训练与 DeepSpeed 优化', 'fabric.html'],
  precision: ['全栈版本与算子精度', 'precision.html'],
  data: ['PB 级数据供给', 'data.html'],
  speculative: ['草稿模型与推测解码', 'speculative.html'],
}

const workloads = {
  pre: [
    [
      '数据快照',
      'Manifest',
      '多语料池离线完成清洗、分词与二进制分片，写入不可变快照清单（SHA-256）与有效 token 预算。调度器通过无状态置换为每个 (dp_rank, worker_id) 分配逻辑槽位，本地 NVMe 按窗口预热。',
      'manifest_hash · token_budget · shard_plan · feistel_seed',
      'BDP 并发读控制 · 按字节命中率 ≥ 75% · 对象校验 0 漏检',
      'data',
    ],
    [
      '同构域执行',
      'Trainer',
      '高频 TP 组锁定单机 NVLink / PPU 机内高速域，跨域边界收敛至 PP 级间或分层 ReduceScatter 网关。按反向就绪序静态分配连续梯度桶，开启 CUDA_DEVICE_MAX_CONNECTIONS=1 保障计算/通信重叠。',
      'rank_map · precision_policy · collective_plan · static_grad_buckets',
      'step p99/p50 ≤ 1.08 · num_alloc_retries = 0 · 0 次静默回退 TCP',
      'fabric',
    ],
    [
      '检查点提交',
      'Checkpoint',
      '在 optimizer.step() 清空梯度后同步拷贝至 Pinned Host（防异步更新撕裂），打包 DCP 模型/FP32 优化器分片、GradScaler/FP8 amax、逐 rank RNG 与精确已消费槽位，两阶段原子发布清单。',
      'update_id · optimizer shards · consumed_cursor · rng_states',
      '连续 vs 恢复样本 ID 100% 匹配 · 写盘限速不挤占训练读流',
      'data',
    ],
    [
      '对照与验收',
      'Gate',
      '锁定相同数据快照与扣除 padding 的有效 token 总数，在同构 NV 拓扑对比调优后的 DeepSpeed 基线；NV/PPU 混训按明确分母（硬件峰值/固定布局关键路径）核算 82% 理论上限并留存 500 步稳态窗口。',
      'effective_tokens/s · p99 step · peak memory · loss parity',
      '稳定窗 + 整作业有效吞吐双口径 · 单卡 OOM 30s 内干净收敛',
      'fabric',
    ],
  ],
  mid: [
    [
      '领域配比',
      'Mixture',
      '领域高价值语料与通用回放按扣除截断后的真实有效 token 配额混合，固定起始基座权重、通用防遗忘回归集以及 4K / 16K / 32K / 128K 分档长度验证桶。',
      'source_id · target_mix · eval_snapshot · length_buckets',
      '来源有效 token 占比偏差 < 0.2% · 通用验证集无异常回退',
      'data',
    ],
    [
      '长上下文',
      'Attention',
      '按 ΣL_i² 上限分桶组批，结合 Zig-Zag Context Parallelism、选择性激活重计算与 Chunked Fused Cross-Entropy 消除末级 18 GiB+ logits 峰值。打包序列强制通过单变量文档隔离单测。',
      'varlen_offsets · position_ids · valid_mask · zig_zag_cp',
      '跨文档 logits 泄漏 < 1e-5 · 全 PP stage 显存 headroom ≥ 10%',
      'precision',
    ],
    [
      '数值回归',
      'Parity',
      '固定同一微批输入与权重，在单卡对比 FP64/FP32 参考路径与 NV/PPU 目标内核，逐层扫描 Softmax、RMSNorm、SwiGLU 与交叉熵梯度，再用完整参数更新核对 AdamW 二阶动量是否漂移。',
      'golden_inputs · first_bad_op · dtype/accum · fp32_reduce',
      '500 步双轨混训 vs 全 NV 基线 loss 相对差 < 0.5%',
      'precision',
    ],
    [
      '领域与通用验收',
      'Gate',
      '按领域、长度分桶与关键信息位置（大海捞针）联合验收模型效果；中断重分片演练核对长短样本覆盖与全局 token 加权分母，避免均值指标遮蔽长尾丢失。',
      'length_bucket · effective_tokens · grouped_eval · reshard_audit',
      '各长度档无显存尖刺 · 恢复后首步梯度与连续路径一致',
      'data',
    ],
  ],
  post: [
    [
      '权重发布',
      'Release',
      'SFT 或上一轮 RL 策略通过黄金评测集后，生成不可变发布清单（绑定目标权重、草稿工件、分词器与模板 SHA-256），经 NCCL/IPC 权重桶热同步推送至采样端并等待全实例指纹 ACK。',
      'target_revision · draft_revision · tokenizer_hash · template_hash',
      '训推共用同一份模板代码 · 灰度回退仅在已提交 token 边界切换',
      'speculative',
    ],
    [
      '目标验证',
      'Rollout',
      '草稿模型提出 k 个候选或树状候选，目标模型单次前向并行验证并按 min(1, p/q) 接受或从归一化残差分布重采样。拒绝后缀立即回滚 PagedAttention 临时 KV 块，落盘精确行为概率与策略版本。',
      'accepted_tokens · behavior_logp · policy_version · kv_commit_len',
      '零滞后同权重 logp 偏差 p99 < 1.5e-2 · 贪心路径比特级一致',
      'speculative',
    ],
    [
      '轨迹消费',
      'Learner',
      '评分端显式区分超时、截断与业务错误并记录 scorer_version。Replay 使用基于信用额度的有界队列施加背压，配合长度分桶或 Partial Rollout，避免硬版本过滤系统性清洗长思维链。',
      'reward_version · response_mask · policy_age · credit_window',
      '长短轨迹入训长度分位无偏 · KL / clip_fraction 曲线平滑',
      '../index.html#note/rollout',
    ],
    [
      '生成与学习验收',
      'Gate',
      '对照无草稿基线按并发区间扫频，观测 Roofline 算力拐点下的 p95 TTFT、ITL、每 token 均时、有效进入梯度更新的轨迹 goodput，以及固定评测集 pass@1 与停止符收敛率。',
      'p95 TTFT/ITL · learner_goodput · dropped_trajectories · eos_rate',
      '高并发自动熔断回退普通解码 · 复述与无限生成率归零',
      'speculative',
    ],
  ],
}

const incidents = {
  fabric: {
    title: '同一训练步的四段时间分解',
    unit: 'ms',
    rows: [
      ['数据就绪', 8],
      ['模型计算', 69],
      ['暴露的跨域通信', 28],
      ['状态提交', 4],
    ],
    highlight: 2,
    checks:
      '先换常驻显存的合成批次重放：若各 rank 到达同一 collective_seq 的时间偏差 < 1.5 ms，而暴露通信仍高达 28 ms，立刻按张量尺寸、RDMA/主机中转路径占比、NIC PFC/ECN 重传与分块重叠核查。示例中 28 ms 已使单步从 81 ms 拖至 109 ms。',
    cmd: 'ethtool -S eth0 | grep -E "pause|ecn|crc|err" ; ./all_reduce_perf -b 8M -e 512M -f 2 -d bfloat16',
  },
  data: {
    title: '同一训练步的四段时间分解',
    unit: 'ms',
    rows: [
      ['数据就绪', 46],
      ['模型计算', 69],
      ['暴露的跨域通信', 7],
      ['状态提交', 4],
    ],
    highlight: 0,
    checks:
      '注意因果反转：其他早到的 rank 会在 All-Reduce 屏障处显示约 40 ms「通信耗时」，但对齐时间线后真正抬升的是慢节点 46 ms 的数据就绪段。按节点拆 fetch_ms / decode_ms / h2d_ms，确认是否触发冷节点缓存击穿或检查点写盘抢占共享带宽。',
    cmd: 'iostat -xz 1 ; py-spy top --pid <worker_pid> ; grep "fetch_wait_ms" /var/log/trainer_rank*.jsonl',
  },
  precision: {
    title: '固定样本下的逐层相对误差跃迁',
    unit: '×10⁻³',
    rows: [
      ['归一化输出', 0.3],
      ['注意力输出', 0.6],
      ['交叉熵梯度', 33],
      ['更新后参数', 8],
    ],
    highlight: 2,
    checks:
      '同一份黄金输入与权重逐层复算，误差在「交叉熵反向梯度」处突然跃迁 55×（0.6 → 33×10⁻³）。立即锁定损失函数与标签边界：检查因果移位是否重复、ignore_index=-100 处理、FP32 累加以及多卡 DDP 有效 token 分母缩放。',
    cmd: 'TORCH_DETERMINISTIC=1 python tools/bisect_layer_parity.py --ckpt step_380 --ref fp64 --stop-first-mismatch',
  },
}

const flow = document.querySelector('#flow-map')
const detail = document.querySelector('#flow-detail')
const workloadButtons = [...document.querySelectorAll('#workloads button')]
function showStep(key, index) {
  const [title, , text, contract, slo, chapter] = workloads[key][index]
  const [label, href] = links[chapter] || ['策略版本排障手记', chapter]
  detail.innerHTML = `<strong>${title}</strong><p>${text}</p>
    <div class="flow-meta">
      <div><small>INTERFACE CONTRACT</small><code>${contract}</code></div>
      <div><small>ACCEPTANCE GATE / SLO</small><code>${slo}</code></div>
    </div>
    <a href="${href}">深入专题 · ${label} ↗</a>`
  for (const [i, button] of [...flow.children].entries()) button.setAttribute('aria-pressed', i === index)
}

function showWorkload(key) {
  for (const button of workloadButtons) button.setAttribute('aria-pressed', button.dataset.workload === key)
  flow.replaceChildren()
  workloads[key].forEach(([title, tag], index) => {
    const button = document.createElement('button')
    button.type = 'button'
    button.innerHTML = `<span>${tag}</span>${title}`
    button.addEventListener('click', () => showStep(key, index))
    flow.append(button)
  })
  showStep(key, 0)
}

const incidentButtons = [...document.querySelectorAll('#incidents button')]
function showIncident(key) {
  const { title, unit, rows, highlight, checks, cmd } = incidents[key]
  const [label, href] = links[key]
  const max = unit === 'ms' ? 80 : 40
  for (const button of incidentButtons) button.setAttribute('aria-pressed', button.dataset.incident === key)
  document.querySelector('#incident').innerHTML = `<strong>${title}</strong> <small class="dim">参考诊断样本 · 单位 ${unit}</small>
    <div class="trace-rows">${rows
      .map(
        ([name, value], i) =>
          `<div class="trace-row ${i === highlight ? 'highlight' : ''}"><span>${name}</span><span class="trace-track" aria-hidden="true"><i style="width:${(value / max) * 100}%"></i></span><output>${value}</output></div>`,
      )
      .join('')}</div>
    <p>${checks}</p>
    <div class="incident-cmd">$ ${cmd}</div>
    <a href="${href}">查看完整排障与设计专题 · ${label} ↗</a>`
}

workloadButtons.forEach((button) => button.addEventListener('click', () => showWorkload(button.dataset.workload)))
incidentButtons.forEach((button) => button.addEventListener('click', () => showIncident(button.dataset.incident)))
showWorkload('pre')
showIncident('fabric')
