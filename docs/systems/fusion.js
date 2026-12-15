// CPU model. All offsets below are in elements of the original packed X.
function swigluCase(tokens, width, mode, constant) {
  const x = []
  for (let row = 0; row < tokens; row++) {
    for (let j = 0; j < width; j++) x.push(constant ? 2 : 1 + row + j / 16)
    for (let j = 0; j < width; j++) x.push(constant ? 2 : 4 * row - 1 - j / 16)
  }
  const sigmoid = g => 1 / (1 + Math.exp(-g))
  const project = (g, u) => g * sigmoid(g) * u
  const reads = (row, j, pitch) => [row * pitch + j, row * pitch + j + width]
  // An explicit copy groups the G and U rows separately. Map each copied
  // element back to X so the read diagram also shows the gradient destination.
  const candidate = (row, j) => {
    const pitch = mode === 'stride' ? 2 * width : width
    const offset = row * pitch + j
    const g = mode === 'copy' ? offset + Math.floor(offset / width) * width : offset
    return [g, g + width]
  }
  const at = ([g, u]) => project(x[g], x[u])
  let maxError = 0
  for (let t = 0; t < tokens; t++) {
    for (let j = 0; j < width; j++) {
      maxError = Math.max(maxError, Math.abs(at(candidate(t, j)) - at(reads(t, j, 2 * width))))
    }
  }
  const index = tokens > 1 ? 1 : 0
  const expected = reads(index, 0, 2 * width)
  const actual = candidate(index, 0)
  const [g, u] = actual
  const p = sigmoid(x[g])
  const delta = project(x[g] + (g === width ? 2 : 0), x[u] + (u === width ? 2 : 0)) - at(actual)
  const leak = (g === width ? x[u] * p * (1 + x[g] * (1 - p)) : 0) +
               (u === width ? x[g] * p : 0)
  return {
    x, expected, actual, index, maxError,
    reference: at(expected), output: at(actual),
    delta: tokens > 1 ? delta : null, leak: tokens > 1 ? leak : null,
  }
}

if (typeof document !== 'undefined') {
  const get = key => document.getElementById(key)
  const set = (key, value) => { get(key).textContent = value }
  const read = name => get('options').elements[name].value
  const render = () => {
    const tokens = Number(read('tokens'))
    const width = Number(read('width'))
    const mode = read('mode')
    const constant = get('constant').checked
    const state = swigluCase(tokens, width, mode, constant)
    const { x, expected, actual, index, reference, output, maxError, delta, leak } = state
    const label = i => (i / width % 2 === 0 ? 'G' : 'U') + Math.floor(i / (2 * width))
    const probe = 'Y[' + index + ', 0]'
    const format = value => value === null ? '—' : value.toFixed(6)
    const buffers = []
    for (let i = 0; i < x.length; i += width) {
      const stateClass = actual.includes(i) ? (expected[actual.indexOf(i)] === i ? 'same' : 'foreign') : ''
      const badges = [expected, actual].map((ids, row) => {
        const role = ids.indexOf(i)
        const name = role < 0 ? '·' : (role === 0 ? 'gate' : 'up')
        const style = row === 1 && role >= 0 && expected[role] !== i ? 'wrong' : ''
        return '<span class="' + style + '">' + name + '</span>'
      }).join('')
      buffers.push('<div class="tile ' + stateClass + '"><b>' + label(i) +
        '</b><small>@' + i + '</small><strong>' + x[i] + '</strong>' + badges + '</div>')
    }
    set('probe', probe)
    set('shape', 'X = [' + tokens + ', ' + 2 * width + ']')
    get('tiles').style.setProperty('--blocks', 2 * tokens)
    get('tiles').classList.toggle('many', tokens > 2)
    get('tiles').innerHTML = buffers.join('')
    const formula = pair => 'SiLU(' + x[pair[0]] + ') × ' + x[pair[1]]
    set('ref-pair', formula(expected))
    set('test-pair', formula(actual))
    set('ref-out', format(reference))
    set('test-out', format(output))
    set('max-error', format(maxError))
    set('change', format(delta))
    set('leak', format(leak))
    const pitch = mode === 'stride' ? 2 * width : width
    set('pitch', (mode === 'copy' ? '拷贝后行距 ' + width : '视图行距 ' + 2 * width) +
      '，实际推进 ' + pitch + ' 个元素。')
    const title = tokens === 1 ? '单行没有跨行寻址，两个跨行探针不适用。'
      : leak === 0 ? '前向与梯度都对齐，跨行依赖消失。'
      : constant ? '前向全部相等，跨行梯度却非零。' : '第二个 token 错读了第一个 token 的值。'
    const reason = mode === 'copy' ? '两份连续副本各自按 H 前进，图上标的是拷贝前的来源。'
      : mode === 'stride' ? '按原视图的实际行距前进，保留共享存储。'
      : tokens === 1 ? '改成两个 token，让行距参与寻址。'
      : '原本要读 @' + expected.join('、@') + '，实际读了 @' + actual.join('、@') + '。'
    set('verdict', title + reason)
    get('verdict').classList.toggle('bad', Boolean(leak))
  }
  get('options').addEventListener('change', render)
  render()
  get('simulator').hidden = false
}
