const $ = (selector) => document.querySelector(selector)
const stages = {
  pre: {
    name: '预训练',
    title: '一批数据怎样变成一次可恢复的更新？',
    intro:
      '以图文预训练为例。先固定一批样本和一次优化器更新，再看每个副本何时拿到数据、梯度如何归约，以及中断后从哪里继续。下面是一条参考路径。',
    steps: [
      [
        '样本分片',
        '同一张图片为什么在多个进程里出现？',
        'TP 组里的多个进程可能共同处理一批样本。先在真正的数据副本之间核对逻辑槽位，再查 IterableDataset 是否为各 worker 分区。固定输入清单，单独改变 worker 数，检查实际消费的槽位与切片。',
        '#note/resume', '对账读取与消费游标',
      ],
      [
        '并行映射',
        '节点数翻倍，步时为什么没有减半？',
        '先固定全局有效目标数。把通信频繁的 TP 放在近邻设备，再用 PP 分摊模型。若最慢一级包含视觉编码器或输出头，按计算时间和在途激活重新分层。每一级层数相同不保证同时完成。',
        'systems/fabric.html#placement', '查看进程组放置与通信开销',
      ],
      [
        '梯度归约',
        '哪个桶真正挡住了参数更新？',
        '把梯度就绪、集合通信提交、设备完成与下一次使用串起来。若有一个副本拿到图像最晚，先回放预解码输入。若各副本同时到达，再只改桶大小，看能否缩短最后一段暴露的通信时间。',
        '#note/straggler', '切换输入等待，复算整步时长',
      ],
      [
        '状态提交',
        '下一步开始写动量时，旧快照已经冻结了吗？',
        '在同一次更新边界保存模型、优化器、随机状态和已消费的数据进度。确认异步暂存完成再允许改写被保存的状态。写盘完成并校验所有分片后才发布清单。比较连续运行与恢复后的第一批目标和梯度。',
        'systems/sources.html#checkpoint', '对照三个框架的检查点实现',
      ],
    ],
    tradeoff:
      '先看容量，再看等待。以理想均衡的非交错流水线为例，P 级、M 个微批的空闲占比约为 (P−1)/(M+P−1)。P = 4 时，M 从 4 提到 12，空闲占比由 3/7 降到 3/15。若同时扩大了全局批量，就不能把差异都归给流水线。用相同目标预算复测步时分布、有效目标吞吐和恢复后的首步。',
  },
  mid: {
    name: '中训练',
    title: '换了领域又拉长窗口，收益究竟从哪里来？',
    intro:
      '把通用图文模型适配到视频与机器人轨迹时，数据配比、窗口长度和执行内核可能同时变化。先留一个短窗基线，每次只引入一项变化，再看哪些结论能延续到完整训练。',
    steps: [
      [
        '基座对照',
        '起点是否相同？',
        '固定起始权重、分词器、图像处理、轨迹切片和评测清单。在原窗口上建立通用与领域两套分数，按长度保留有效目标数和峰值显存。后续不能沿用截断比例不同的总均分。',
        'systems/training-101.html#embodied', '核对机器人轨迹与回合边界',
      ],
      [
        '领域混合',
        '按篇数采样，实际训练了多少领域内容？',
        '假设两类文档篇数相同，领域文档平均长度为通用文档的四倍，按输入位置就已占 80%。再分开统计视觉前缀、有效监督和 padding。固定窗口只调配比，同时检查领域提升与通用能力回退。',
        'systems/training-101.html#mixture', '改变混合比例并重算贡献',
      ],
      [
        '窗口扩展',
        '长样本没变多，哪一级先超出显存？',
        '固定混合清单，先单独拉长窗口。分别看在途激活、输出头与临时工作区。若单条长序列放不下就试 CP。若短文打包才发生漂移，先检查文档间可见性、位置约定与监督边界。',
        '#note/packing', '对比连续因果与分段掩码',
      ],
      [
        '执行路径',
        '误差是形状引起，还是设备实现引起？',
        '先在原设备重放长窗口，再固定权重、输入和上游梯度，只替换一个算子或传输路径。检查输出、反向、归约和优化器的一步差异。若单步正确，继续验证长跑与恢复。',
        'systems/fusion.html#proof', '用相邻位置的扰动排查融合算子',
      ],
    ],
    tradeoff:
      '固定卡数及 TP、PP，CP 从 1 提到 4 时，DP 从 32 降到 8。每微批序列数和长度不变，若要保持全局序列数就把累积次数乘四。若长度也变成四倍，先按新窗口重算有效目标数。验收时并列检查长短任务、峰值余量和每秒有效目标数。',
  },
  post: { name: '后训练' },
}

const trainingNotes = ['pre', 'mid'].flatMap((stage) => NOTES.filter((n) => n.stage === stage))
const postNotes = NOTES.filter((n) => n.stage === 'post')
const postTraining = 'https://yunhe12x.github.io/post-training-101/?lang=zh'

const noteTags = {
  straggler: ['NCCL · Nsight · Rank', '四卡时间线', '核对整步收益'],
  resume: ['DCP · 数据游标 · RNG', '中断回放', '验证缩容恢复'],
  context: ['70B · 1F1B · CP', '显存预算', '重算全局批量'],
  packing: ['FlashAttention · RoPE', '掩码实验', '排查多卡边界'],
  rollout: ['GRPO · LogP · 背压', '轨迹筛选', '验收有效吞吐'],
  'sft-loss': ['聊天模板 · DDP', '梯度分母', '核对生成模板'],
  'alloc-watchdog': ['Allocator · Watchdog', '跨流依赖', '选择恢复方案'],
  'hetero-sync': ['NV / PPU · RDMA', '归约反例', '核对合流条件'],
}

const reader = $('#reader'),
  finder = $('#finder'),
  query = $('#query'),
  article = $('#article'),
  progressBar = $('#reader-progress')
const arrow = '<svg><use href="#arrow"/></svg>'
const escapeText = (text) => {
  const span = document.createElement('span')
  span.textContent = text
  return span.innerHTML
}

function entry(note) {
  const index = String((note.stage === 'post' ? postNotes : trainingNotes).indexOf(note) + 1).padStart(2, '0')
  const [tags, example] = noteTags[note.id] || ['Field Note', '工程手记']
  return `<a class="entry ${note.stage}" href="#note/${note.id}">
    <small>${index} / ${stages[note.stage].name}</small>
    <div class="entry-body">
      <h3>${escapeText(note.title)}</h3>
      <p>${escapeText(note.summary)}</p>
      <div class="entry-tags"><span>${escapeText(tags)}</span><em>${escapeText(example)}</em></div>
    </div>${arrow}</a>`
}

function updateReaderProgress() {
  if (!progressBar || !reader.open) return
  const max = reader.scrollHeight - reader.clientHeight
  const ratio = max > 0 ? Math.min(1, Math.max(0, reader.scrollTop / max)) : 0
  progressBar.style.transform = `scaleX(${ratio})`
}
reader.addEventListener('scroll', updateReaderProgress, { passive: true })

function showStage(key) {
  if (key === 'post') {
    $('#meta').textContent = '后训练  /  延伸阅读'
    article.innerHTML = `<h2 id="title">回答错了，先查监督还是采样？</h2>
      <p>指令微调里，先核对哪些目标真的贡献了梯度。在线学习里，再追一条回答由哪版策略生成、最终有没有被学习器使用。完整的算法与执行过程在后训练专题。</p>
      <a class="next" href="${postTraining}#loop">进入 Post-Training 101 ${arrow}</a>
      <h3>两个可单独复查的问题</h3>${postNotes.map(entry).join('')}`
    return
  }
  const stage = stages[key]
  $('#meta').textContent = stage.name + '  /  阶段架构'
  article.innerHTML = `<h2 id="title">${stage.title}</h2><p>${stage.intro}</p>
    <h3>沿一次更新逐段检查</h3>
    <div class="flow" role="group" aria-label="查看各环节的设计">
      ${stage.steps.map(([label], i) => `<button><b>0${i + 1}</b>${label}</button>`).join('')}
    </div>
    <div id="step" aria-live="polite"></div>
    <h3>${key === 'pre' ? '把流水线填满后，批量也变了吗？' : '扩大 CP 后，还在比较同一个批量吗？'}</h3><p>${stage.tradeoff}</p>
    <h3>相关排障手记</h3>${NOTES.filter((n) => n.stage === key)
      .map(entry)
      .join('')}`
  const steps = article.querySelectorAll('.flow button')
  steps.forEach((button, i) => {
    button.onclick = () => {
      steps.forEach((b) => b.setAttribute('aria-pressed', b === button))
      const [, question, check, href, text] = stage.steps[i]
      $('#step').innerHTML = `<strong>${escapeText(question)}</strong><p>${escapeText(check)}</p>
        <a href="${href}">${escapeText(text)} →</a>`
      updateReaderProgress()
    }
  })
  steps[0].click()
}

function showNote(note) {
  const [, example, checkLabel] = noteTags[note.id] || ['', '排障手记', '查看文末判断']
  $('#meta').textContent = stages[note.stage].name + '  /  ' + example
  const collection = note.stage === 'post' ? postNotes : trainingNotes
  const next = collection[(collection.indexOf(note) + 1) % collection.length]
  article.innerHTML = `<h2 id="title">${escapeText(note.title)}</h2>
    <p class="article-lead">${escapeText(note.summary)}</p>
    <p><a href="#note/${note.id}/check" data-check>${escapeText(checkLabel)} ↓</a>　　
      ${note.stage === 'post' ? `<a href="${postTraining}#${note.id}">后训练实验 ↗</a>` : `<a href="#stage/${note.stage}">${stages[note.stage].name}流程 →</a>`}</p>
    ${note.html}
    <a class="next" href="#note/${next.id}">下一篇 · ${escapeText(next.title)}${arrow}</a>`
  const checkHeading = [...article.querySelectorAll('h3')].at(-1)
  checkHeading.tabIndex = -1
  checkHeading.dataset.checkpoint = ''
  article.querySelectorAll('a[href^="https://"]').forEach((link) => {
    link.target = '_blank'
    link.rel = 'noopener'
  })
  if (note.lab) {
    labs[note.lab](article.querySelector('.experiment'))
  }
}

function route() {
  const [type, id, part] = location.hash.slice(1).split('/')
  const note = type === 'note' && NOTES.find((n) => n.id === id)
  const stage = note?.stage || (type === 'stage' && Object.hasOwn(stages, id) && id)
  if (!stage) {
    reader.close()
    document.title = '分布式训练框架 · 预训练与中训练'
    return
  }
  finder.close()
  reader.className = stage
  if (!note) showStage(stage)
  else if (!reader.open || article.dataset.note !== note.id) showNote(note)
  article.dataset.note = note?.id || ''
  document.title = $('#title').textContent + ' · 分布式训练框架'
  if (!reader.open) reader.showModal()
  reader.scrollTop = 0
  const check = note && part === 'check' && article.querySelector('[data-checkpoint]')
  if (check) {
    reader.scrollTop = check.getBoundingClientRect().top - reader.querySelector('.dialog-head').getBoundingClientRect().bottom - 10
  }
  const focusTarget = check || reader.querySelector('.dismiss')
  focusTarget.focus({ preventScroll: true })
  updateReaderProgress()
}

function dismiss(dialog) {
  if (dialog !== reader) return dialog.close()
  if (history.state?.fromSection) {
    history.back()
  } else {
    const section = reader.classList.contains('post')
      ? 'post-training'
      : location.hash.startsWith('#stage/') ? 'stages' : 'notes'
    history.replaceState(null, '', '#' + section)
    route()
    document.getElementById(section).scrollIntoView({ behavior: 'instant' })
  }
}

document.querySelectorAll('dialog').forEach((dialog) => {
  dialog.querySelector('.dismiss').onclick = () => dismiss(dialog)
  dialog.addEventListener('cancel', (event) => {
    event.preventDefault()
    dismiss(dialog)
  })
  dialog.addEventListener('click', (event) => {
    if (event.target !== dialog) return
    const box = dialog.getBoundingClientRect()
    if (
      event.clientX < box.left ||
      event.clientX > box.right ||
      event.clientY < box.top ||
      event.clientY > box.bottom
    )
      dismiss(dialog)
  })
})

document.addEventListener('click', (event) => {
  if (event.button !== 0 || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return
  const link = event.target.closest('a[href^="#"]')
  if (!event.target.closest('.menu')) menu(false)
  if (!link) return
  if (/^#(note|stage)\//.test(link.hash)) {
    event.preventDefault()
    if (reader.open) history.replaceState(history.state, '', link.hash)
    else history.pushState({ fromSection: true }, '', link.hash)
    route()
  } else if (reader.open) {
    reader.close()
  }
})
window.addEventListener('hashchange', route)

function menu(show) {
  $('#nav').classList.toggle('show', show)
  $('.menu').setAttribute('aria-expanded', show)
}
$('.menu').onclick = () => menu(!$('#nav').classList.contains('show'))
const links = [...$('#nav').children]
function highlightNav() {
  const top = $('header').offsetHeight + 36
  const end = scrollY + innerHeight >= document.documentElement.scrollHeight - 3
  const active = end
    ? links.at(-1)
    : links.filter((link) => $(link.hash).getBoundingClientRect().top <= top).at(-1)
  for (const link of links) {
    if (link === active) link.setAttribute('aria-current', 'location')
    else link.removeAttribute('aria-current')
  }
}
window.addEventListener('scroll', highlightNav, { passive: true })
window.addEventListener('resize', highlightNav)

function filter(key) {
  $('#filters')
    .querySelectorAll('button')
    .forEach((b) => b.setAttribute('aria-pressed', b.dataset.filter === key))
  $('#entries').innerHTML = trainingNotes.filter((n) => key === 'all' || n.stage === key)
    .map(entry)
    .join('')
}
for (const [key, stage] of Object.entries({ all: { name: '全部' }, ...stages })) {
  if (key === 'post') continue
  const button = document.createElement('button')
  button.dataset.filter = key
  button.textContent = stage.name
  button.onclick = () => filter(key)
  $('#filters').append(button)
}

function search() {
  const words = query.value.trim().toLowerCase().split(/\s+/)
  const cases = [...document.querySelectorAll('.debug-cases a')].filter(link => {
    const index = (link.textContent + ' ' + link.dataset.terms).toLowerCase()
    return words.every(word => index.includes(word))
  }).map(link => {
    const [topic, title, label] = [...link.children].map(node => escapeText(node.textContent))
    return `<a class="entry pre" href="${link.getAttribute('href')}"><small>排障实验</small>
      <div class="entry-body"><h3>${title}</h3><p>${topic} · ${label}</p></div>${arrow}</a>`
  })
  const matches = trainingNotes.filter((n) => {
    const index = [stages[n.stage].name, ...(noteTags[n.id] || []), n.title, n.summary, n.html.replace(/<[^>]*>/g, ' ')]
      .join(' ')
      .toLowerCase()
    return words.every((word) => index.includes(word))
  })
  $('#results').innerHTML =
    cases.concat(matches.map(entry)).join('') || '<p>没有找到相关内容，试试「eBPF」「壁仞」「JAX」或「数据」。</p>'
}
function openSearch() {
  if ($('dialog[open]')) return
  query.value = ''
  search()
  finder.showModal()
  query.focus()
}
document.querySelectorAll('.open-search').forEach((button) => (button.onclick = openSearch))
query.oninput = search
finder.onkeydown = (event) => {
  if (event.isComposing) return
  if (event.key === 'Enter' && event.target === query) {
    event.preventDefault()
    $('#results a')?.click()
  } else if (['ArrowUp', 'ArrowDown'].includes(event.key)) {
    event.preventDefault()
    const choices = [query, ...document.querySelectorAll('#results a')]
    const delta = event.key === 'ArrowUp' ? -1 : 1
    choices[(choices.indexOf(document.activeElement) + delta + choices.length) % choices.length].focus()
  }
}
document.addEventListener('keydown', (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') {
    event.preventDefault()
    openSearch()
  }
  if (event.key === 'Escape') menu(false)
})

initWorkload(initTopology(), initSystemMap())
initAlgorithms()
filter('all')
highlightNav()
route()
