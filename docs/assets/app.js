const $ = (selector) => document.querySelector(selector)
const stages = {
  pre: {
    name: '预训练',
    title: '把一个训练步跑稳，再放大到千卡',
    intro:
      '从单步更新的原子边界画整套系统：输入侧保证任意中断后样本序列确定性重放，计算侧用 CUDA Event 与 Flight Recorder 解释每一微秒的等待来源，状态侧以两阶段原子提交守住千卡长跑的恢复基线。',
    steps: [
      [
        '数据分片',
        '以不可变快照（Snapshot SHA-256）锁定语料与分词器，按 (dp_rank, worker_id) 二级切分逻辑槽位。后台四层缓存异步预热，主循环显式签收已消费游标，杜绝读取偏移覆盖消费边界。',
      ],
      [
        '并行映射',
        '强约束将高频 TP 通信留在单机 8 卡 NVLink 域；跨机优先用 PP 切层（首尾 stage 少切 1–2 层抵消 Embedding/LM Head），剩余卡数分配给 DP + ZeRO-1/2。启动前强制校验 PCIe LnkSta、NVLink 与 NIC 固件。',
      ],
      [
        '梯度同步',
        '反向按参数就绪顺序排布静态连续梯度桶（零动态 malloc），通信流与计算流通过非阻塞 CUDA Event 握手。开启 CUDA_DEVICE_MAX_CONNECTIONS=1 与 expandable_segments，稳定压低 step p99/p50 ≤ 1.08。',
      ],
      [
        '状态提交',
        '在 optimizer.step() 清空梯度后截取同代快照：模型、FP32 优化器状态、GradScaler/FP8 amax、逐 rank RNG 与数据消费游标。先同步拷贝至 Pinned Host，再后台限速刷盘并原子发布清单。',
      ],
    ],
    tradeoff:
      '拉高 PP 级数能线性分摊静态权重显存，却会放大 1F1B 气泡 (PP−1)/M 与 Stage 0 在途激活峰值。配置选型时必须锁定全局有效 token 批量，同时验收有效 token/s、p99 尾延迟、分配器重试次数与断电重分片恢复时间。',
  },
  mid: {
    name: '中训练',
    title: '换语料、拉长窗口，逐变量拆解验证',
    intro:
      '中训练承接基座预训练与指令微调之间的领域增强和长上下文扩展（4K → 32K/128K）。核心原则是将「领域配比变化」「窗口长度扩展」「并行/内核切换」拆为三个独立变更，让每次回归都能精确归因到单个变量。',
    steps: [
      [
        '基座评测',
        '锁定起始 checkpoint、分词器与防泄漏评测快照，建立通用能力、领域知识与多长度区间（4K/16K/32K/128K）基线分数，并同步采集全 PP stage 的初始显存与吞吐基线。',
      ],
      [
        '领域混合',
        '按扣除 padding 后的真实有效 token 统计配比（若领域长文均值是通用文档的 4 倍，等篇数采样会让领域 token 飙升至 80%）。在固定窗口下完成配比消融，并监控通用验证集遗忘曲线。',
      ],
      [
        '窗口扩展',
        '分档拉长序列并按 ΣL_i² 分桶组批。单篇长文开启 Zig-Zag Context Parallelism 与选择性重计算，并用 Chunked Fused Cross-Entropy 削平末级 LM Head 18 GiB+ 显存尖峰；短文打包强制通过单变量 logits 隔离单测。',
      ],
      [
        '异构与精度验收',
        'NV/PPU 混训与长窗口内核升级先过 FP64/FP32 单算子对齐、500 步双轨 loss 回归（相对差 < 0.5%）与多位置大海捞针检索测试，确认正确性达标后再接收吞吐收益。',
      ],
    ],
    tradeoff:
      'Context Parallelism 以 Ring K/V 通信带宽换取序列激活显存的线性下降，但会直接吃掉 DP 副本数（如 CP 1→4 使 DP 32→8）。为维持全局批量必须按比例放大梯度累积步数，并重新核算通信重叠效率。',
  },
  post: {
    name: '后训练',
    title: '把采样、评分、学习与发布接成确定性闭环',
    intro:
      '统一后训练框架把 Rollout 采样、Verifier 评分、Replay 队列、Learner 更新与 Evaluation 发布解耦为强契约接口。SFT 严控模板边界与全局有效分母，在线 RL 则用策略版本与行为概率守住异步吞吐下的算法稳定性。',
    steps: [
      [
        '监督微调',
        '按对话轮次逐段 tokenize 并同步生成 assistant-only 掩码，强制覆盖 EOS 终止符、过滤全 -100 空监督样本。多卡 DDP/累积先汇总全局有效 token 总数，彻底消除短回答梯度权重放大偏差。',
      ],
      [
        '策略采样',
        '经 NCCL/IPC 权重桶热同步发布新策略并等待采样器指纹 ACK。轨迹在生成启动瞬间绑定不可变 policy_version，落盘与训练端采样分布严格一致的 behavior_logp；长生成可挂 EAGLE-3/MTP 草稿加速。',
      ],
      [
        '评分与学习',
        '评分端显式区分超时、截断与答案错误并绑定 scorer_version。Replay 队列施加信用额度背压，对长思维链采用分桶配额或 Partial Rollout，防止硬版本过滤系统性清洗高难推理样本。',
      ],
      [
        '评测与发布',
        '上线前必跑「零滞后同权重 logp 对账」（要求 p99 偏差 < 1.5e-2）与固定提示集复述/截断检查。按请求区间观测 p95 TTFT/ITL、有效进入梯度的轨迹 goodput 与 KL 散度曲线。',
      ],
    ],
    tradeoff:
      '提高异步采样并发可迅速填满学习器算力，却会放大队列滞后与 off-policy 漂移。真正决定迭代速度的不是原始采样 token/s，而是「未触发 KL 失控、无长度偏置且有效参与梯度更新的轨迹产出」。',
  },
}

const noteTags = {
  straggler: ['NCCL · Nsight · RoCE', '12 min'],
  resume: ['DCP · Cursor · RNG', '10 min'],
  context: ['70B 显存 · 1F1B · CP', '11 min'],
  packing: ['FlashAttn · RoPE · Mask', '10 min'],
  rollout: ['GRPO · LogP · 背压', '11 min'],
  'sft-loss': ['ChatML · DDP 分母', '10 min'],
  'alloc-watchdog': ['Allocator · Watchdog', '9 min'],
  'hetero-sync': ['NV/PPU · RDMA · 精度', '10 min'],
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
  const index = String(NOTES.indexOf(note) + 1).padStart(2, '0')
  const [tags, readTime] = noteTags[note.id] || ['Field Note', '8 min']
  return `<a class="entry ${note.stage}" href="#note/${note.id}">
    <small>${index} / ${stages[note.stage].name}</small>
    <div class="entry-body">
      <h3>${escapeText(note.title)}</h3>
      <p>${escapeText(note.summary)}</p>
      <div class="entry-tags"><span>${escapeText(tags)}</span><em>${escapeText(readTime)}</em></div>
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
  const [tags] = noteTags[note.id] || ['']
  $('#meta').textContent = stages[note.stage].name + '  /  排障手记' + (tags ? '  ·  ' + tags : '')
  const next = NOTES[(NOTES.indexOf(note) + 1) % NOTES.length]
  article.innerHTML = `<h2 id="title">${escapeText(note.title)}</h2>
    <p class="article-lead">${escapeText(note.summary)}</p>${note.html}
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
  updateReaderProgress()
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
    matches.map(entry).join('') || '<p>没有找到相关手记，试试「显存」「NCCL」「RoPE」或「采样」。</p>'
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
