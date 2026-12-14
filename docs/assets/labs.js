function experiment(container, title, labels, render) {
  container.innerHTML = `<div class="line"><strong>${title}</strong><small>模拟示例</small></div>
    <div class="options" role="group" aria-label="${title}"></div><div class="plot" aria-live="polite"></div>`
  const options = container.querySelector('.options')
  const plot = container.querySelector('.plot')
  labels.forEach((label, i) => {
    const button = document.createElement('button')
    button.textContent = label
    button.onclick = () => {
      for (const b of options.children) b.setAttribute('aria-pressed', b === button)
      plot.innerHTML = render(i)
    }
    options.append(button)
  })
  options.firstChild.click()
}

const labs = {
  timeline(container) {
    experiment(container, '对齐同一同步点', ['输入延迟', '预取就绪'], (fast) => {
      const ready = [12, 16, fast ? 14 : 62, 11]
      const compute = 56,
        transfer = 22
      const latest = Math.max(...ready)
      const bars = ready
        .map((start, i) => {
          const segments = [start, compute, latest - start, transfer]
          return `<div class="trace"><b>Rank ${i}</b><div>${segments
            .map((ms, j) => `<i class="seg${j}" style="width:${ms / 1.4}%" title="${ms} ms"></i>`)
            .join('')}</div></div>`
        })
        .join('')
      return `${bars}<div class="legend">
        <span><i class="seg0"></i>等输入</span><span><i class="seg1"></i>计算</span>
        <span><i class="seg2"></i>等同伴</span><span><i class="seg3"></i>通信</span>
        </div><p>这一步用时 <strong>${latest + compute + transfer} ms</strong>。Rank 0 等了 ${latest - ready[0]} ms，传输仍用 22 ms。</p>`
    })
  },
  mask(container) {
    experiment(container, '文档间的注意力', ['连续因果', '分段隔离'], (isolated) => {
      const ids = ['A1', 'A2', 'A3', 'B1', 'B2']
      const rows = ids.map((label, i) => {
        const row = ids
          .map((_, j) => {
            const cross = i >= 3 && j < 3
            const state = j > i || (cross && isolated) ? 'hidden' : cross ? 'cross' : 'visible'
            return `<i class="${state}"></i>`
          })
          .join('')
        return `<b>${label}</b>${row}`
      })
      return `<div class="matrix" aria-hidden="true"><b></b>${ids.map((id) => '<b>' + id + '</b>').join('')}${rows.join('')}</div>
        <p>${isolated ? '跨文档连接已清零。B1 只能访问自身，B2 可以访问 B1 和 B2。' : '橙色的 6 条连接跨越了边界。B1 和 B2 都能访问 A 的 3 个 token。'}</p>`
    })
  },
  lag(container) {
    experiment(container, '学习器版本 v12', ['同版本', '允许落后 1 版', '允许落后 3 版'], (mode) => {
      const limit = [0, 1, 3][mode]
      const versions = [8, 9, 11, 10, 12, 11]
      const kept = versions.filter((v) => 12 - v <= limit).length
      const cells = versions.map(
        (v) =>
          `<div class="${12 - v <= limit ? 'keep' : ''}">v${v}<small>${12 - v <= limit ? '保留' : '丢弃'}</small></div>`,
      )
      return `<div class="queue">${cells.join('')}</div><p>6 条轨迹中保留 <strong>${kept} 条</strong>。版本差的上限为 ${limit}，这里没有按回答长度加权。</p>`
    })
  },
}
