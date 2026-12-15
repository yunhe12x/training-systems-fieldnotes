'use strict'

// One square feature plane. All indices are zero-based, and ends are exclusive.
function poolWindows(n, m) {
  return Array.from({ length: m }, (_, i) => ({
    start: Math.floor(i * n / m),
    end: Math.ceil((i + 1) * n / m)
  }))
}

function poolForward(x, bins) {
  return bins.map(row => bins.map(col => {
    let sum = 0
    for (let i = row.start; i < row.end; i++) {
      for (let j = col.start; j < col.end; j++) sum += x[i][j]
    }
    const area = (row.end - row.start) * (col.end - col.start)
    return { sum, area, mean: sum / area }
  }))
}

function poolComponents(g, bins, row, col) {
  const terms = []
  for (const [i, rows] of bins.entries()) {
    if (row < rows.start || row >= rows.end) continue
    for (const [j, cols] of bins.entries()) {
      if (col < cols.start || col >= cols.end) continue
      const area = (rows.end - rows.start) * (cols.end - cols.start)
      terms.push({ i, j, area, gradient: g[i][j] / area })
    }
  }
  return terms
}

// Independent two-pass gather. No per-output writes to a shared input slot.
function poolGather(g, n) {
  const m = g.length
  const weights = Array.from({ length: m }, (_, i) => {
    // Equivalent integer endpoints, computed independently of poolWindows.
    const start = Math.trunc(i * n / m)
    const end = 1 + Math.trunc(((i + 1) * n - 1) / m)
    return Array.from({ length: n }, (_, p) => p >= start && p < end ? 1 / (end - start) : 0)
  })
  const horizontal = g.map(row => Array.from({ length: n }, (_, col) =>
    row.reduce((sum, value, j) => sum + weights[j][col] * value, 0)))
  return Array.from({ length: n }, (_, row) =>
    Array.from({ length: n }, (_, col) =>
      horizontal.reduce((sum, values, i) => sum + weights[i][row] * values[col], 0)))
}

function poolDifference(x, g, bins, row, col) {
  function objective(change) {
    const copy = x.map(values => values.slice())
    copy[row][col] += change
    return poolForward(copy, bins).reduce((loss, outputs, i) =>
      loss + outputs.reduce((sum, cell, j) => sum + cell.mean * g[i][j], 0), 0)
  }
  return (objective(1) - objective(-1)) / 2
}

function numberedPlane(n) {
  return Array.from({ length: n }, (_, r) => Array.from({ length: n }, (_, c) => 1 + r * n + c))
}

function initPool() {
  const el = id => document.getElementById(id)
  const rowControl = el('pool-row')
  const colControl = el('pool-col')
  const buttons = Array.from(document.querySelectorAll('#pool-lab [data-shape]'))
  const input = el('x-grid')
  const output = el('y-grid')
  const fmt = x => String(Number(x.toFixed(8)))
  let n, m, bins, x, g, y, gathered

  function update() {
    const row = +rowControl.value
    const col = +colControl.value
    el('row-text').textContent = row
    el('col-text').textContent = col
    const terms = poolComponents(g, bins, row, col)
    const { i, j } = terms[0]
    const first = y[i][j]
    const rows = bins[i]
    const cols = bins[j]
    for (let pos = 0; pos < n * n; pos++) {
      const r = Math.floor(pos / n)
      const c = pos % n
      const inWindow = rows.start <= r && r < rows.end && cols.start <= c && c < cols.end
      input.children[pos].classList.toggle('in-window', inWindow)
      input.children[pos].classList.toggle('selected', row === r && col === c)
    }
    for (const cell of output.children) cell.classList.remove('in-window')
    for (const term of terms) output.children[term.i * m + term.j].classList.add('in-window')

    // For equal-area windows, add the integer numerators before dividing.
    const dx = terms.every(term => term.area === first.area)
      ? terms.reduce((sum, term) => sum + g[term.i][term.j], 0) / first.area
      : terms.reduce((sum, term) => sum + term.gradient, 0)
    const contributions = terms.map(term => g[term.i][term.j] + '/' + term.area).join(' + ')
    const part = terms.map(term => 'G[' + term.i + ',' + term.j + ']').join('、')
    const gatheredValue = gathered[row][col]
    const numerical = poolDifference(x, g, bins, row, col)
    const error = Math.max(Math.abs(dx - numerical), Math.abs(dx - gatheredValue))
    const passed = error <= 1e-8
    const approx = Math.abs(dx - Number(fmt(dx))) > 1e-12 ? ' ≈ ' : ' = '
    el('pixel-summary').textContent = `X[${row},${col}] · 覆盖 ${terms.length} 个窗口 · 梯度${approx}${fmt(dx)}`
    el('pool-mean').textContent = `X[${row},${col}] = ${x[row][col]}。行 [${rows.start},${rows.end})，列 [${cols.start},${cols.end})。Y[${i},${j}] = ${first.sum}/${first.area} = ${fmt(first.mean)}。`
    el('pool-grad').textContent = `${terms.length} 个窗口贡献 ${part}。∂L/∂X[${row},${col}] = ${contributions}${approx}${fmt(dx)}。`
    el('pool-check').textContent = `${passed ? '通过' : '需要复核'} · 两遍归约 ${fmt(gatheredValue)}，中心差分 ${fmt(numerical)}，相对解析值的最大绝对误差 ${error.toExponential(2)}（阈值 1e−8）。`
    el('pool-check').classList.toggle('issue', !passed)
  }

  function setShape(size) {
    n = size
    m = n === 13 ? 6 : 4
    bins = poolWindows(n, m)
    x = numberedPlane(n)
    g = numberedPlane(m)
    y = poolForward(x, bins)
    gathered = poolGather(g, n)
    for (const button of buttons) button.setAttribute('aria-pressed', String(+button.dataset.shape === n))
    for (const control of [rowControl, colControl]) control.max = n - 1
    el('input-size').textContent = n + ' × ' + n
    el('output-size').textContent = m + ' × ' + m
    input.style.setProperty('--count', n)
    output.style.setProperty('--count', m)
    input.replaceChildren(...x.flat().map((value, pos) => {
      const cell = document.createElement('span')
      cell.textContent = value
      cell.dataset.pos = pos
      return cell
    }))
    output.replaceChildren(...y.flat().map((cell, pos) => {
      const tile = document.createElement('span')
      const grad = document.createElement('small')
      grad.textContent = g[Math.floor(pos / m)][pos % m]
      tile.append(fmt(cell.mean), grad)
      return tile
    }))
    update()
  }

  for (const control of [rowControl, colControl]) control.addEventListener('input', update)
  for (const button of buttons) button.addEventListener('click', () => setShape(+button.dataset.shape))
  // Direct selection is optional. The same input is fully reachable via both ranges.
  input.addEventListener('click', event => {
    const pos = event.target.dataset.pos
    if (pos === undefined) return
    rowControl.value = Math.floor(pos / n)
    colControl.value = pos % n
    update()
  })
  setShape(13)
}

if (typeof document !== 'undefined') initPool()
