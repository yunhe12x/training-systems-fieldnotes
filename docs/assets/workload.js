// The examples separate the number of valid loss targets from the input-token budget.
const TrainingBudget = (() => {
  function loss(validB) {
    const validA = 4096
    return {
      global: (2 * validA + 4 * validB) / (validA + validB),
      weightB: validB / (validA + validB),
      relativeWeight: validA / validB,
    }
  }
  function windowCost(length, CP) {
    const sequences = 4194304 / length
    const { DP } = Mesh.sizes({ TP: 8, PP: 4, CP })
    return {
      sequences,
      DP,
      microbatches: sequences / DP,
      // Equal-length examples, one causal sequence per row, no padding.
      pairRatio: (length + 1) / (4096 + 1),
      localLength: length / CP,
    }
  }
  return { loss, windowCost }
})()

function initWorkload(applyTopology, showMesh) {
  const select = (selector) => document.querySelector(selector)
  const format = (n) => n.toLocaleString('en-US')
  const validB = select('#valid-b')
  function showLoss() {
    const n = Number(validB.value)
    const { global, weightB, relativeWeight } = TrainingBudget.loss(n)
    select('#valid-bar').style.width = (n / 4096) * 100 + '%'
    select('#valid-count').textContent = format(n)
    select('#loss-global').textContent = global.toFixed(3)
    select('#loss-insight').textContent =
      n === 4096
        ? '两个副本的有效目标数相同，两种算法得到相同的损失。把 B 调短，就能看到等权平均开始偏离训练目标。'
        : 'B 只贡献了 ' + (weightB * 100).toFixed(1) +
          '% 的有效目标。若给它 50% 的权重，B 中每个 token 的系数将是 A 中的 ' +
          Number(relativeWeight.toFixed(2)) + ' 倍。'
  }
  validB.addEventListener('input', showLoss)
  showLoss()

  let length = 32768
  let cp = 4
  const windows = document.querySelectorAll('[data-window]')
  const sizes = document.querySelectorAll('[data-cp]')
  function showBudget() {
    const { sequences, DP, microbatches, pairRatio, localLength } = TrainingBudget.windowCost(length, cp)
    for (const b of windows) b.setAttribute('aria-pressed', Number(b.dataset.window) === length)
    for (const b of sizes) b.setAttribute('aria-pressed', Number(b.dataset.cp) === cp)
    select('#seq-count').textContent = format(sequences)
    select('#pair-cost').textContent = pairRatio.toFixed(2) + '×'
    select('#replicas').textContent = DP
    select('#accum').textContent = microbatches
    select('#budget-insight').textContent =
      '每个 CP 分片处理 ' + format(localLength) + ' 个查询位置。' +
      (cp === 1 ? '增加 CP 可缩短本地序列，但需要跨卡交换 K/V。' :
        '与相同窗口的 CP 1 相比，每副本累积 ' + cp + ' 倍的微批才能保持输入预算。') +
      '位置对数只表示注意力工作量，不能直接换算为训练耗时。'
  }
  for (const b of [...windows, ...sizes]) {
    b.addEventListener('click', () => {
      if (b.dataset.window) length = Number(b.dataset.window)
      else cp = Number(b.dataset.cp)
      showBudget()
    })
  }
  select('#apply-mesh').addEventListener('click', () => {
    applyTopology({ TP: 8, PP: 4, CP: cp }, TrainingBudget.windowCost(length, cp).sequences)
    showMesh()
  })
  showBudget()

  function followHash() {
    const section = location.hash.slice(1)
    // Keep the selected panel when opening a linked note or inspecting the cluster.
    if (section && !['pretraining', 'midtraining', 'stage/pre', 'stage/mid'].includes(section)) return
    const mid = section === 'midtraining' || section === 'stage/mid'
    for (const [name, active] of [['pre', !mid], ['mid', mid]]) {
      const link = select('#' + name + 'training')
      select('#' + name + '-lab').hidden = !active
      if (active) link.setAttribute('aria-current', 'true')
      else link.removeAttribute('aria-current')
    }
  }
  window.addEventListener('hashchange', followHash)
  followHash()
}
