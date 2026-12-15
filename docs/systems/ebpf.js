// Synthetic, relative timestamps in nanoseconds. No kernel or browser telemetry.
const labels = {
  enter: '进入调用', out: '切出 · 睡眠', preempt: '切出 · 可运行',
  wake: '被唤醒', resume: '重新上核', exit: '退出调用', cut: '观测结束'
}
const samples = {
  17: [740, 850, 1000, 12000, 15999, 18000, 28000, 32000, 2100000],
  31: [620, 1300, 2000, 4900, 9999, 16000, 23000, 37000, 45000, 2700000, 3400000]
}

function events(mode, wakeUs = mode === 'queue' ? 360 : 8060) {
  const rows = [['enter', 0], [mode === 'preempt' ? 'preempt' : 'out', 160000]]
  if (mode !== 'loss' && mode !== 'preempt') rows.push(['wake', wakeUs * 1000])
  rows.push(['resume', 8260000], mode === 'cut' ? ['cut', 8300000] : ['exit', 8400000])
  return rows
}

// Input is one ordered call. Only the loss preset assumes an isolated missing
// wakeup with an intact pair of switches. Ambiguous switch pairs fail closed.
function replay(rows) {
  if (rows[0]?.[0] !== 'enter') throw new Error('missing entry')
  const spans = []
  const totals = { on: 0, sleep: 0, run: 0, unknown: 0 }
  let last = rows[0][1]
  if (!Number.isSafeInteger(last) || last < 0) throw new Error('invalid clock')
  let state = 'on'
  const span = (kind, end) => {
    if (end !== last) spans.push({ kind, ns: end - last })
    totals[kind] += end - last
    last = end
  }
  for (let i = 1; i < rows.length; i++) {
    const [event, time] = rows[i]
    if (!Number.isSafeInteger(time) || time < rows[i - 1][1]) throw new Error('invalid clock')
    if (state === 'on' && (event === 'out' || event === 'preempt')) {
      span('on', time)
      state = event === 'out' ? 'asleep' : 'ready'
    } else if (state === 'asleep' && event === 'wake') {
      span('sleep', time)
      state = 'ready'
    } else if (state === 'ready' && event === 'wake') {
      // A repeated wake must not restart the runnable timer.
      continue
    } else if ((state === 'ready' || state === 'asleep') && event === 'resume') {
      span(state === 'ready' ? 'run' : 'unknown', time)
      state = 'on'
    } else if (event === 'cut' || (event === 'exit' && state === 'on')) {
      if (i !== rows.length - 1) throw new Error('multiple endpoints')
      span(state === 'on' ? 'on' : 'unknown', time)
      return { spans, totals, elapsed: time - rows[0][1], complete: event === 'exit' }
    } else {
      throw new Error('invalid switch pair')
    }
  }
  throw new Error('missing endpoint')
}

function slotOf(ns) {
  if (!Number.isSafeInteger(ns) || ns < 0) throw new Error('invalid duration')
  const us = Math.floor(ns / 1000)
  if (us >= 2 ** 31) return 32
  return 32 - Math.clz32(us)
}

function distribution(worker, trace) {
  const threads = worker === 'all' ? ['17', '31'] : [worker]
  const values = threads.flatMap(tid => samples[tid])
  const pending = Number(threads.includes('17') && !trace.complete)
  if (threads.includes('17') && trace.complete) values.push(trace.elapsed)
  const buckets = Array(33).fill(0)
  for (const ns of values) buckets[slotOf(ns)]++
  const rank = Math.ceil(95 * values.length / 100)
  let cumulative = 0
  const index = buckets.findIndex(n => (cumulative += n) >= rank)
  const exact = values.sort((a, b) => a - b)[rank - 1]
  return { buckets, pending, rank, count: values.length, index, exact, threads }
}

const fmt = n => n.toLocaleString('en-US', { maximumFractionDigits: 3 })
const usText = ns => fmt(ns / 1000) + ' μs'
const interval = k => k === 32 ? '≥ ' + fmt(2 ** 31) + ' μs' :
  '[' + (k === 0 ? 0 : 2 ** (k - 1)) + ', ' + 2 ** k + ') μs'

function finding(trace) {
  const { sleep, run, unknown } = trace.totals
  if (!trace.complete) return ['这一笔尚未完成', '观测已覆盖 ' + usText(trace.elapsed) + '。只知道真实耗时至少这么长。下方直方图少一笔，未完成数增加一笔。']
  if (unknown) return ['离核总时长可信，内部无法拆分', '此例仅缺唤醒明细。两次切换之间的 ' + usText(unknown) + ' 记为未知，内核已配对的完整调用仍进入直方图。']
  if (trace.spans[1]?.kind === 'run' && !sleep) return ['切出后几乎全程可运行', '从切出到重新上核的 ' + usText(run) + ' 计作排队。检查线程竞争和组级限流，独立核对 CPU 使用情况。']
  if (sleep > run) return ['先查睡眠发生在哪个阶段', '线程睡眠 ' + usText(sleep) + '。它可能在等文件系统、锁或其他内核工作。只凭这一段无法给共享盘定责。']
  if (sleep === run) return ['睡眠和排队各占一半', '两段各 ' + usText(run) + '。分别改变依赖位置与 CPU 供给，再观察哪一段跟随变化。']
  return ['先查唤醒后的 CPU 排队', '线程已经可运行，却又等了 ' + usText(run) + '。对照同一时窗内的限流记录和并发线程数。']
}

if (typeof document !== 'undefined') {
  const get = id => document.getElementById(id)
  const put = (id, value) => { get(id).textContent = value }
  const make = (tag, text) => {
    const el = document.createElement(tag)
    el.textContent = text
    return el
  }
  let trace
  let worker = 'all'

  function drawHistogram() {
    const { buckets, pending, rank, count, index, exact, threads } = distribution(worker, trace)
    put('counts', count + ' / ' + pending)
    put('interval', interval(index))
    put('exact', usText(exact))
    const max = Math.max(...buckets)
    const end = Math.max(14, buckets.findLastIndex(n => n > 0))
    get('bars').replaceChildren(...buckets.slice(0, end + 1).map((n, i) => {
      const bar = make('div', '')
      const hint = interval(i) + ' · ' + n + ' 次'
      bar.setAttribute('aria-label', hint)
      bar.setAttribute('role', 'img')
      bar.title = hint
      if (i === index) bar.className = 'quantile'
      const fill = make('i', '')
      fill.style.height = (n / max) * 85 + 'px'
      bar.append(make('b', String(n)), fill, make('span', String(i)))
      return bar
    }))
    put('status', '按耗时排序的第 ' + rank + ' 笔落在蓝色桶 ' + index + '。横轴为桶编号，柱顶为调用次数。空尾桶省略。')
    get('raw').replaceChildren(...threads.map(tid => {
      const extra = tid !== '17' ? '' : trace.complete ? '，' + trace.elapsed + '（回放）' : '，回放调用未完成'
      return make('p', 'T' + tid + '（ns）　' + samples[tid].join('，') + extra)
    }))
  }

  function drawTrace(mode, wakeUs) {
    const rows = events(mode, wakeUs)
    trace = replay(rows)
    const wake = rows.find(row => row[0] === 'wake')
    get('events').replaceChildren(...rows.map(([name, time]) => {
      const row = make('li', '')
      row.append(make('span', labels[name]), make('b', fmt(time)))
      if (name === 'wake') row.className = 'wake'
      return row
    }))
    get('slices').replaceChildren(...trace.spans.map(({ kind, ns }) => {
      const segment = make('i', '')
      segment.dataset.part = kind
      segment.style.flexGrow = ns
      return segment
    }))
    for (const [kind, ns] of Object.entries(trace.totals)) put(kind, usText(ns))
    put('duration-label', trace.complete ? '调用墙钟耗时' : '已观察到的下界')
    put('duration', (trace.complete ? '' : '≥ ') + usText(trace.elapsed))
    get('wake').closest('label').hidden = !wake || !trace.complete
    if (wake) {
      get('wake').value = wake[1] / 1000
      put('wake-at', usText(wake[1]))
      get('wake').setAttribute('aria-valuetext', usText(wake[1]))
    }
    const [title, reason] = finding(trace)
    put('diagnosis', title)
    put('reason', reason)
    for (const btn of document.querySelectorAll('[data-mode]')) {
      btn.setAttribute('aria-pressed', String(btn.dataset.mode === mode))
    }
    drawHistogram()
  }

  for (const button of document.querySelectorAll('[data-mode]')) {
    button.addEventListener('click', () => drawTrace(button.dataset.mode))
  }
  for (const button of document.querySelectorAll('[data-worker]')) {
    button.addEventListener('click', () => {
      worker = button.dataset.worker
      for (const btn of document.querySelectorAll('[data-worker]')) {
        btn.setAttribute('aria-pressed', String(btn.dataset.worker === worker))
      }
      drawHistogram()
    })
  }
  get('wake').addEventListener('input', event => {
    const value = Number(event.target.value)
    drawTrace(value === 8060 ? 'sleep' : value === 360 ? 'queue' : 'custom', value)
  })
  drawTrace('sleep')
  for (const group of document.querySelectorAll('.switches')) group.hidden = false
}
