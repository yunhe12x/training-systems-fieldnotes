// Logical rank order for the illustration, not a requirement of any launcher.
const Mesh = (() => {
  const total = 1024
  const axes = ['TP', 'CP', 'PP', 'DP']
  const options = { TP: [1, 2, 4, 8], PP: [1, 2, 4, 8, 16], CP: [1, 2, 4, 8] }
  function sizes({ TP, PP, CP }) {
    return { TP, CP, PP, DP: total / (TP * CP * PP) }
  }
  function group(config, axis, rank) {
    const shape = sizes(config)
    const stride = axes.slice(0, axes.indexOf(axis)).reduce((s, dim) => s * shape[dim], 1)
    const first = rank - (Math.floor(rank / stride) % shape[axis]) * stride
    return Array.from({ length: shape[axis] }, (_, i) => first + i * stride)
  }
  return { total, options, sizes, group }
})()

function initTopology() {
  const names = { TP: '张量并行', PP: '流水线并行', CP: '上下文并行', DP: '数据并行' }
  const descriptions = {
    TP: '同一层的 QKV / MLP 权重按行列切分，每层前向反向各触发 2 次高频率 AllReduce（开序列并行时为 AllGather + ReduceScatter）。强约束留在单机 8 卡 NVLink 域内，避免跨机网卡成为硬瓶颈。',
    PP: '将 Transformer 层连续切分到相邻 stage，仅在阶段边界走 P2P 激活/梯度传输。1F1B 调度下 Stage 0 需缓存最多 PP 个在途微批激活，且须用足够大的微批数 M 降低理想均衡下的空闲占比 (PP−1)/(M+PP−1)。',
    CP: '沿序列长度切分超长上下文，采用 Zig-Zag 均衡切块保证下三角因果注意力 FLOPs 均等；通过 Ring P2P 双缓冲异步交换远端 K/V，以带宽换取线性下降的激活显存。',
    DP: '各独立数据副本处理不同微批，反向按梯度桶执行 ReduceScatter / AllReduce。本示例将 FP32 主权重与优化器状态在 DP × CP 间分片。保持每微批序列数和全局批量时，DP 减半就要把梯度累积次数翻倍。',
  }
  const defaults = { TP: 8, PP: 4, CP: 2 }
  let globalBatch = 256,
    config = { ...defaults },
    axis = 'TP'
  const grid = document.querySelector('#grid'),
    rank = document.querySelector('#rank')
  const params = document.querySelector('#params'),
    groups = document.querySelector('#groups'),
    telemetry = document.querySelector('#mesh-telemetry')
  const cells = []
  for (let i = 0; i < Mesh.total; i++) {
    if (i % 8 === 0) {
      const node = document.createElement('div')
      node.className = 'node'
      grid.append(node)
    }
    const cell = document.createElement('div')
    cell.className = 'gpu'
    cell.dataset.rank = i
    cell.title = `节点 ${Math.floor(i / 8)} · GPU ${i % 8} · Rank ${i}`
    grid.lastChild.append(cell)
    cells.push(cell)
  }
  for (const [key, label] of Object.entries(names)) {
    const button = document.createElement('button')
    button.textContent = key + ' · ' + label.slice(0, -2)
    button.dataset.axis = key
    button.onclick = () => {
      axis = key
      update()
    }
    groups.append(button)
    if (key === 'DP') continue
    const control = document.createElement('div')
    control.className = 'param'
    control.innerHTML = `${label} <b>${key}</b><div class="options" role="group" aria-label="${label}"></div>`
    for (const value of Mesh.options[key]) {
      const option = document.createElement('button')
      option.textContent = value
      option.dataset.key = key
      option.onclick = () => {
        config[key] = value
        axis = key
        update()
      }
      control.lastChild.append(option)
    }
    params.append(control)
  }
  function update() {
    const current = Number(rank.value)
    const { TP, PP, CP, DP } = Mesh.sizes(config)
    const group = Mesh.group(config, axis, current)
    const nodes = new Set(group.map((id) => Math.floor(id / 8))).size
    document.querySelector('#dp').textContent = DP
    document.querySelector('#formula').textContent = `TP ${TP} × PP ${PP} × CP ${CP} × DP ${DP} = 1024`
    document.querySelector('#rank-value').value = current
    document.querySelector('#members').textContent = `${group.length} 张卡 · ${nodes} 台节点`
    if (telemetry) {
      // Reference 70B Dense (Ψ=70e9) in BF16 weights (2Ψ) + BF16 grads (2Ψ) + FP32 AdamW ZeRO-1 (12Ψ/DP_total)
      const psi = 70e9 / (1024 ** 3) // Convert parameter counts × bytes to GiB.
      const zeroShard = DP * CP
      const weightGb = (2 * psi) / (TP * PP)
      const gradGb = (2 * psi) / (TP * PP)
      const optGb = (12 * psi) / (TP * PP * zeroShard)
      const stateGb = weightGb + gradGb + optGb
      // With one sequence per microbatch every DP rank needs an integer number of microbatches.
      const microbatches = globalBatch / DP
      const feasible = Number.isInteger(microbatches)
      const bubblePct = PP === 1 ? 0 : ((PP - 1) / (microbatches + PP - 1)) * 100
      const busFactor = group.length <= 1 ? 0 : (2 * (group.length - 1)) / group.length
      const domainNote =
        axis === 'TP'
          ? nodes === 1
            ? '机内 NVLink 全速'
            : `跨 ${nodes} 节点（高延迟风险）`
          : axis === 'PP'
            ? `Stage ${Math.floor(current / (TP * CP)) % PP} · 在途 ≤ ${PP} 微批`
            : axis === 'CP'
              ? `激活按 1/${CP} 分摊 · Ring K/V`
              : `Ring BusBW 系数 ${busFactor.toFixed(2)}×`
      telemetry.innerHTML = `<div class="tele-head">70B 参考模型工程核算 <small>BF16 + ZeRO-1 · GBS=${globalBatch}</small></div>
        <div class="tele-grid">
          <div><span>单卡模型态</span><strong>${stateGb.toFixed(1)} GiB</strong></div>
          <div><span>1F1B 气泡</span><strong>${feasible ? bubblePct.toFixed(1) + '%' : '—'}</strong></div>
          <div><span>每副本累积</span><strong>${feasible ? microbatches + ' μB' : '批量小于 DP'}</strong></div>
          <div><span>${axis} 域状态</span><strong>${domainNote}</strong></div>
        </div><p>每微批 1 条序列，模型态按均匀切层、优化器状态在 DP × CP 间分片估算，不含激活与通信缓存。${feasible ? '' : '请减少 DP 或增大全局序列数。'}</p>`
    }
    params
      .querySelectorAll('button')
      .forEach((b) => b.setAttribute('aria-pressed', config[b.dataset.key] === Number(b.textContent)))
    groups
      .querySelectorAll('button')
      .forEach((b) => b.setAttribute('aria-pressed', axis === b.dataset.axis))
    grid.querySelectorAll('.lit,.focus').forEach((cell) => (cell.className = 'gpu'))
    for (const id of group) cells[id].className = 'gpu ' + (id === current ? 'focus' : 'lit')
    grid.setAttribute(
      'aria-label',
      `Rank ${current} 的 ${axis} 组有 ${group.length} 张卡，分布在 ${nodes} 台节点`,
    )
    document.querySelector('#explain').textContent =
      group.length === 1
        ? `${axis} = 1，当前未启用${names[axis]}。该维度只有选中的 rank 自身。`
        : descriptions[axis]
  }
  rank.oninput = update
  grid.onclick = (event) => {
    if (event.target.dataset.rank !== undefined) {
      rank.value = event.target.dataset.rank
      update()
    }
  }
  document.querySelector('#reset').onclick = () => {
    config = { ...defaults }
    globalBatch = 256
    axis = 'TP'
    rank.value = 0
    update()
  }
  update()
  return (shape, batch) => {
    config = { ...shape }
    globalBatch = batch
    axis = 'CP'
    update()
  }
}
