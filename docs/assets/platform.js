const links = {
  fabric: ['异构训练与 DeepSpeed 优化', 'fabric.html'],
  precision: ['全栈版本与算子精度', 'precision.html'],
  data: ['PB 级数据供给', 'data.html'],
  speculative: ['草稿模型与推测解码', 'speculative.html'],
}

const workloads = {
  pre: [
    ['数据快照', 'Manifest', '多个语料池先独立写入清单和 token 预算。调度器为每个 DP 副本分发可重放的逻辑分片，读取端按位置预取近期需要的块。', 'manifest_hash · token_budget · shard_plan', 'data'],
    ['同构域执行', 'Trainer', '频繁交换参数或中间激活的组优先留在同构高速域，跨厂商先尝试放在流水级边界。实际放置要由通信量、阶段计算时间和慢级显存一起决定。', 'rank_map · precision_policy · collective_plan', 'fabric'],
    ['检查点提交', 'Checkpoint', '写入端提交同一步的参数分片、优化器和采样进度。恢复时从已提交的消费位置继续，先对齐样本 ID 与学习率，再扩容。', 'update_id · optimizer shards · consumed_cursor', 'data'],
    ['对照与验收', 'Gate', '锁定数据序列和有效 token 数，在同一种 NV 设备上对照 DeepSpeed；另外对 NV／PPU 作业建立负载相关的上界并报告分母。', 'tokens/s · p99 step · peak memory · loss', 'fabric'],
  ],
  mid: [
    ['领域配比', 'Mixture', '领域数据按有效 token 配额与通用回放混合，记录每个语料池实际贡献。固定初始模型、短序列回归集与长序列长度分桶。', 'source_id · target_mix · eval_snapshot', 'data'],
    ['长上下文', 'Attention', '按序列长度预算调度微批。变长注意力和上下文并行要传递正确的序列边界、位置与掩码，再用单独样本回放验证等价。', 'cu_seqlens · position_ids · valid_mask', 'precision'],
    ['数值回归', 'Parity', '固定同一批 token，逐层比较 NV 和 PPU 路径。先查 softmax／归一化、梯度与缩放状态，再用一次完整更新定位误差是否累积。', 'golden_inputs · first_bad_op · dtype/accum', 'precision'],
    ['领域与通用验收', 'Gate', '按领域、长度与来源统计质量和显存尾部。恢复演练跟踪长短样本分布、累积微批与 token 权重，避免统计平均值遮住丢失。', 'length_bucket · effective_tokens · grouped_eval', 'data'],
  ],
  post: [
    ['权重发布', 'Release', '基座或 SFT 策略通过评测后发布。生成端在同一个发布清单内固定目标、草稿、分词器和运行时兼容性。', 'target_revision · draft_revision · tokenizer_hash', 'speculative'],
    ['目标验证', 'Rollout', '草稿提出候选，目标模型验证并提交最终 token。落地行为概率时要对齐训练端采样定义，绑定实际用来生成该轨迹的目标策略版本。', 'accepted_tokens · behavior_logp · policy_version', 'speculative'],
    ['轨迹消费', 'Learner', '评分端区分超时、截断、业务失败和有效奖励。学习端按采样时的策略版本检查滞后，对从不同后端产生的样本核对屏蔽与概率。', 'reward_version · response_mask · policy_age', '../index.html#note/rollout'],
    ['生成与学习验收', 'Gate', '对照无草稿路径检查输出正确性。按负载区间看 TTFT、ITL、吞吐、有效轨迹产出、版本滞后与训练指标。', 'p95 TTFT/ITL · goodput · dropped trajectories', 'speculative'],
  ],
}

const incidents = {
  fabric: {
    title: '同一训练步的四段时间',
    unit: 'ms',
    rows: [['数据就绪', 8], ['模型计算', 69], ['暴露的跨域通信', 28], ['状态提交', 4]],
    highlight: 2,
    checks: '先用固定显存中的批次重放。若各 rank 到达同一通信操作的时间接近，且跨域完成依旧慢，再按张量大小、路径、格式转换和重试细分。示例中应先查跨域传输，随后核对切块重叠是否真的缩短了关键路径。',
  },
  data: {
    title: '同一训练步的四段时间',
    unit: 'ms',
    rows: [['数据就绪', 46], ['模型计算', 69], ['暴露的跨域通信', 7], ['状态提交', 4]],
    highlight: 0,
    checks: '同组早到的 rank 也会在通信中等待。这里最先抬升的是数据就绪时间。按节点对齐分片读取、解压、组批、H2D 与队列余量，核对是否只有冷节点或热点分片滞后。',
  },
  precision: {
    title: '固定样本下的相对误差示例',
    unit: '×10⁻³',
    rows: [['归一化输出', .3], ['注意力输出', .6], ['交叉熵梯度', 33], ['更新后参数', 8]],
    highlight: 2,
    checks: '同一份输入逐层复算，将误差首次跃迁缩小到损失反向。分开检查标签掩码和 GPU 核的累加精度，随后用固定 2 rank 的批次核对全局分母与梯度。',
  },
}

const flow = document.querySelector('#flow-map')
const detail = document.querySelector('#flow-detail')
const workloadButtons = [...document.querySelectorAll('#workloads button')]
function showStep(key, index) {
  const [title, , text, contract, chapter] = workloads[key][index]
  const [label, href] = links[chapter] || ['策略版本排障手记', chapter]
  detail.innerHTML = `<strong>${title}</strong><p>${text}</p><code>${contract}</code><br><a href="${href}">${label} ↗</a>`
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
  const { title, unit, rows, highlight, checks } = incidents[key]
  const [label, href] = links[key]
  const max = unit === 'ms' ? 80 : 40
  for (const button of incidentButtons) button.setAttribute('aria-pressed', button.dataset.incident === key)
  document.querySelector('#incident').innerHTML = `<strong>${title}</strong> <small class="dim">模拟数据 · ${unit}</small>
    <div class="trace-rows">${rows.map(([name, value], i) => `<div class="trace-row ${i === highlight ? 'highlight' : ''}"><span>${name}</span><span class="trace-track" aria-hidden="true"><i style="width:${value / max * 100}%"></i></span><output>${value}</output></div>`).join('')}</div>
    <p>${checks}</p><a href="${href}">${label} ↗</a>`
}

workloadButtons.forEach(button => button.addEventListener('click', () => showWorkload(button.dataset.workload)))
incidentButtons.forEach(button => button.addEventListener('click', () => showIncident(button.dataset.incident)))
showWorkload('pre')
showIncident('fabric')
