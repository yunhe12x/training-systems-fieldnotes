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
    TP: '同一层的张量分给组内各卡计算，再交换部分结果。这里把 TP 组放在一台节点内，减少高频跨机通信。',
    PP: '各级负责连续的模型层，前向传递激活，反向传回梯度。级数增加时，要用足够多的微批来填充流水线。',
    CP: '同一条长序列切给多张卡。注意力仍需要交换其他分片的 K/V，激活显存的节省伴随着通信开销。',
    DP: '各个副本处理不同的微批，相同模型分片的梯度需要同步。固定全局批量时，改变 DP 还要重新计算累积步数。',
  }
  const defaults = { TP: 8, PP: 4, CP: 2 }
  let config = { ...defaults },
    axis = 'TP'
  const grid = document.querySelector('#grid'),
    rank = document.querySelector('#rank')
  const params = document.querySelector('#params'),
    groups = document.querySelector('#groups')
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
    axis = 'TP'
    rank.value = 0
    update()
  }
  update()
}
