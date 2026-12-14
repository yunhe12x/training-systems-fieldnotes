const $ = (selector) => document.querySelector(selector)
const stages = {
  pre: {
    name: '预训练',
    title: '把一个训练步跑稳，再放大到千卡',
    intro:
      '我从一个训练步的边界开始画架构。输入端要能复现这一批数据，计算端要能解释每张卡在等谁，输出端要能从一次完整更新恢复。扩容之前，先跑通小规模的连续训练和中断恢复。',
    steps: [
      [
        '数据分片',
        '固定语料清单和采样种子，按数据副本划分样本。属于同一个副本的模型分片协作处理同一批输入。记录打包边界、有效 token 和已消费位置。',
      ],
      [
        '并行映射',
        '优先把频繁交换张量的 TP 组放在机内。跨机用 PP 切层，再按剩余卡数复制模型。对照每级的激活峰值和耗时，层数平均不保证负载平均。',
      ],
      [
        '梯度同步',
        '前向和反向按微批推进，在约定的累积边界完成必要的梯度同步。对齐同组 rank 的时间线，把等待输入、计算和暴露在关键路径上的通信分开。',
      ],
      [
        '状态提交',
        '一次更新完成后，给模型、优化器、调度器和采样游标同一个步号。切换到新检查点前，先验证全部分片都已持久化。',
      ],
    ],
    tradeoff:
      '增加流水线级数能减少单卡承载的层数，也会拉长填充和排空时间。比较配置时，我会固定全局批量和序列长度，同时看有效 token 吞吐、尾部步时和恢复时间。',
  },
  mid: {
    name: '中训练',
    title: '换语料、拉长窗口，分别验证',
    intro:
      '这里把基座预训练之后、指令微调之前的领域继续训练和长上下文扩展归入中训练。我习惯把数据配比、序列长度和并行配置分成三次变化，让每次对照只回答一个问题。',
    steps: [
      [
        '基座评测',
        '锁定起始检查点、分词器与评测样本。保存通用验证集、领域集和不同长度区间的基线，排除评测数据进入训练清单的情况。',
      ],
      [
        '领域混合',
        '按真正参与训练的 token 统计配比。若领域文档平均长度是通用文档的四倍，等篇数混合会让领域 token 约占八成。先固定窗口与预算，再调采样权重。',
      ],
      [
        '窗口扩展',
        '分档增加长度，区分单篇长文与短文打包。前者检查位置编码和跨段依赖，后者检查各自的注意力边界、位置编号和监督掩码。',
      ],
      [
        '回归验收',
        '保留同一套短上下文与领域对照集。在长文中改变关键信息的位置，逐档比较任务效果、每秒有效 token 和各流水线级的显存峰值。',
      ],
    ],
    tradeoff:
      '上下文并行可以分摊序列激活，同时占用原本分给数据副本的卡。若还要维持全局批量，就得重新计算微批数，并确认增加的通信值得这部分显存收益。',
  },
  post: {
    name: '后训练',
    title: '把采样、学习与评测接成闭环',
    intro:
      '在统一训练框架里，我把采样、回放、学习和评测拆成独立接口。SFT 可以直接消费固定样本，在线强化学习则需要知道每条轨迹由哪个策略产生。两条路径共享数据约定，分别处理监督信号和版本。',
    steps: [
      [
        '监督微调',
        '按聊天模板生成 token 和标签。逐个检查角色边界、回答起点、停止符和截断后的有效标签数，用单批过拟合先验证训练输入。',
      ],
      [
        '策略采样',
        '给每次发布的策略分配版本。采样端把输入、回答 token、行为概率、结束原因和实际使用的权重版本一起写入轨迹。',
      ],
      [
        '评分与学习',
        '把奖励绑定到具体的回答和评分器版本，区分超时与答案错误。消费端核查轨迹新鲜度，按算法需要保留行为概率与有效位置掩码。',
      ],
      [
        '评测与发布',
        '在相同问题和解码设置下对照新旧策略。跟踪任务效果、输出长度与失败类型，再发布通过验证的版本，等采样器确认加载后开始下一轮。',
      ],
    ],
    tradeoff:
      '增加采样并发可以减少学习器空转，也会让未消费的轨迹变旧。我更关注有多少有效回答真正参与了更新，以及被过滤掉的回答是否集中在长任务。',
  },
}
const reader = $('#reader'),
  finder = $('#finder'),
  query = $('#query'),
  article = $('#article')
const arrow = '<svg><use href="#arrow"/></svg>'
const escapeText = (text) => {
  const span = document.createElement('span')
  span.textContent = text
  return span.innerHTML
}

function entry(note) {
  const index = String(NOTES.indexOf(note) + 1).padStart(2, '0')
  return `<a class="entry ${note.stage}" href="#note/${note.id}">
    <small>${index} / ${stages[note.stage].name}</small>
    <div><h3>${escapeText(note.title)}</h3><p>${escapeText(note.summary)}</p></div>${arrow}</a>`
}

function showStage(key) {
  const stage = stages[key]
  $('#meta').textContent = stage.name + '  /  阶段架构'
  article.innerHTML = `<h2 id="title">${stage.title}</h2><p>${stage.intro}</p>
    <h3>训练流程</h3>
    <div class="flow" role="group" aria-label="查看各环节的设计">
      ${stage.steps.map(([label], i) => `<button><b>0${i + 1}</b>${label}</button>`).join('')}
    </div>
    <p id="step" aria-live="polite"></p>
    <h3>架构取舍</h3><p>${stage.tradeoff}</p>
    <h3>相关排障手记</h3>${NOTES.filter((n) => n.stage === key)
      .map(entry)
      .join('')}`
  const steps = article.querySelectorAll('.flow button')
  steps.forEach((button, i) => {
    button.onclick = () => {
      steps.forEach((b) => b.setAttribute('aria-pressed', b === button))
      $('#step').textContent = stage.steps[i][1]
    }
  })
  steps[0].click()
}

function showNote(note) {
  $('#meta').textContent = stages[note.stage].name + '  /  排障手记'
  const next = NOTES[(NOTES.indexOf(note) + 1) % NOTES.length]
  article.innerHTML = `<h2 id="title">${escapeText(note.title)}</h2>
    <p>${escapeText(note.summary)}</p>${note.html}
    <a class="next" href="#note/${next.id}">下一篇 · ${escapeText(next.title)}${arrow}</a>`
  article.querySelectorAll('a[href^="https://"]').forEach((link) => {
    link.target = '_blank'
    link.rel = 'noopener'
  })
  if (note.lab) {
    labs[note.lab](article.querySelector('.experiment'))
  }
}

function route() {
  const [type, id] = location.hash.slice(1).split('/')
  const note = type === 'note' && NOTES.find((n) => n.id === id)
  const stage = note?.stage || (type === 'stage' && Object.hasOwn(stages, id) && id)
  if (!stage) {
    reader.close()
    document.title = '千卡训练手记 · Cluster Notes'
    return
  }
  finder.close()
  reader.className = stage
  if (note) showNote(note)
  else showStage(stage)
  document.title = $('#title').textContent + ' · 千卡训练手记'
  if (!reader.open) reader.showModal()
  reader.scrollTop = 0
  reader.querySelector('.dismiss').focus({ preventScroll: true })
}

function dismiss(dialog) {
  if (dialog !== reader) return dialog.close()
  if (history.state?.fromSection) {
    history.back()
  } else {
    const section = location.hash.startsWith('#stage/') ? 'stages' : 'notes'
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
  $('#entries').innerHTML = NOTES.filter((n) => key === 'all' || n.stage === key)
    .map(entry)
    .join('')
}
for (const [key, stage] of Object.entries({ all: { name: '全部' }, ...stages })) {
  const button = document.createElement('button')
  button.dataset.filter = key
  button.textContent = stage.name
  button.onclick = () => filter(key)
  $('#filters').append(button)
}

function search() {
  const words = query.value.trim().toLowerCase().split(/\s+/)
  const matches = NOTES.filter((n) => {
    const index = [stages[n.stage].name, n.title, n.summary, n.html.replace(/<[^>]*>/g, ' ')]
      .join(' ')
      .toLowerCase()
    return words.every((word) => index.includes(word))
  })
  $('#results').innerHTML =
    matches.map(entry).join('') || '<p>没有找到相关手记，试试「显存」或「采样」。</p>'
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

initTopology()
initSystemMap()
filter('all')
highlightNav()
route()
