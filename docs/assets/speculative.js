const scenarios = {
  mismatch: {
    draft: ['A', 'B', 'X', 'D'],
    accepted: 2,
    next: 'C',
    verified: '前两个 token 匹配。第 3 个目标 token 是 C；草稿 X 被拒绝，D 所依赖的上下文随之失效。',
    committed: '提交 A B C。回收 X、D 的临时状态，后续从 A B C 继续。',
  },
  all: {
    draft: ['A', 'B', 'C', 'D'],
    accepted: 4,
    next: 'E',
    verified: '四个草稿 token 都与目标匹配。目标模型已经给出接在 D 后的位置预测 E。',
    committed: '提交 A B C D E。保留已验证前缀的缓存；目标补发的 E 进入下一轮真实前缀。',
  },
}

const modes = [...document.querySelectorAll('#verify-demo [data-mode]')]
const drafts = document.querySelector('#draft-row')
const committed = document.querySelector('#commit-row')
const status = document.querySelector('#verify-status')
const advance = document.querySelector('#verify-next')
let mode = 'mismatch'
let step = 0

function token(value, kind, label) {
  const span = document.createElement('span')
  span.className = `token ${kind}`
  span.textContent = `${value} · ${label}`
  return span
}

function renderRound() {
  const scenario = scenarios[mode]
  drafts.replaceChildren(...scenario.draft.map((value, index) => {
    if (!step) return token(value, '', '提议')
    if (index < scenario.accepted) return token(value, 'accepted', '匹配')
    if (index === scenario.accepted) return token(value, 'rejected', '拒绝')
    return token(value, 'discarded', '丢弃')
  }))
  const output = scenario.draft.slice(0, scenario.accepted).map(value => token(value, 'accepted', '草稿'))
  output.push(token(scenario.next, 'target', '目标'))
  committed.replaceChildren(...(step > 1 ? output : []))
  if (step < 2) committed.textContent = '等待提交'
  status.textContent = ['草稿阶段，候选只在临时状态内。', scenario.verified, scenario.committed][step]
  advance.textContent = ['执行目标验证', '提交并更新缓存', '本轮完成'][step]
  advance.disabled = step === 2
  for (const button of modes) button.setAttribute('aria-pressed', button.dataset.mode === mode)
}

for (const button of modes) {
  button.addEventListener('click', () => {
    mode = button.dataset.mode
    step = 0
    renderRound()
  })
}
advance.addEventListener('click', () => {
  step++
  renderRound()
})
document.querySelector('#verify-reset').addEventListener('click', () => {
  step = 0
  renderRound()
})
renderRound()

const inputs = [...document.querySelectorAll('#gain-demo input')]
function renderGain() {
  const [depth, probability, draftCost, verifyCost] = inputs.map(input => input.valueAsNumber)
  const values = [depth, probability + '%', (draftCost / 100).toFixed(2), (verifyCost / 100).toFixed(2)]
  for (const [index, input] of inputs.entries()) {
    document.getElementById(input.id + '-value').value = values[index]
  }
  let expectedTokens = 1
  for (let i = 1; i <= depth; i++) expectedTokens += (probability / 100) ** i
  const cost = (depth * draftCost + verifyCost) / 100
  const speedup = expectedTokens / cost
  const verdict = Math.abs(speedup - 1) < .005 ? '与逐 token 解码接近。' :
    speedup > 1 ? '这个样例下有单请求收益。' : '这个样例下每个 token 更贵。'
  document.querySelector('#gain-result').textContent = `期望提交 ${expectedTokens.toFixed(2)} 个 token，每轮耗时 ${cost.toFixed(2)} 单位。相对逐 token 解码速度为 ${speedup.toFixed(2)}×。${verdict}`
}
inputs.forEach(input => input.addEventListener('input', renderGain))
renderGain()
