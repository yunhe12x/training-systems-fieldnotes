// The browser only renders decisions computed by the Rust reference.
(() => {
  const byId = id => document.getElementById(id)
  const confirm = byId('confirmed')
  const limits = document.querySelectorAll('[data-quota]')
  const choices = document.querySelectorAll('[data-policy]')
  const verdicts = {
    Quota: ['配额不足 · 等待准入','集群有卡不等于当前租户有权再用八张。先排队或申请可借配额，不触发跨区派发或抢占。'],
    Fragmented: ['资源碎片 · 继续排队','A01 可用四张卡。A02 和 A03 分别只剩两张，无法为同一个 Pod 提供四张同机 GPU。'],
    AwaitRelease: ['已请求让出 · 尚未分配','A02 上有可恢复的低优先级批次，持有两张卡和八个逻辑 CPU。只有检查点提交并且设备实际释放后，才能把资源算进空闲量。'],
    AwaitData: ['等待远端数据 · 尚未派发','B 区有完整节点，但要等相同版本的数据和检查点可读。此时如果先占卡，等待数据的时间也会计入资源消耗。'],
    Reclaim: ['本地可放置 · A01 + A02','A02 的两张卡和八个逻辑 CPU 已归还。两台机器同时满足要求。被让出的作业还要从检查点恢复，这部分成本也要计入。'],
    Remote: ['异地可放置 · B02 + B03','三台机器都能放下一个 Pod。B01 的 GPU 到网卡要跨 NUMA 域，因此优先选择 B02 和 B03，整组放在 B 区。']
  }
  let quota = 8
  let policy = 'Wait'

  function render() {
    const ready = confirm.checked && policy !== 'Wait'
    const [, , , state, selected] = placementReplay.cases.find(([q, p, ok]) => q === quota && p === policy && ready === ok)
    for (const el of limits) el.setAttribute('aria-pressed', Number(el.dataset.quota) === quota)
    for (const el of choices) {
      el.setAttribute('aria-pressed', el.dataset.policy === policy)
      el.disabled = quota < 8
    }
    byId('condition').hidden = quota < 8 || policy === 'Wait'
    byId('condition-label').textContent = policy === 'Remote' ? 'B 区数据和检查点副本已就绪' : 'A02 已保存检查点并归还资源'
    const [title, reason] = verdicts[state === 'Place' ? policy : state]
    const decision = byId('decision')
    decision.textContent = title
    decision.dataset.state = state
    byId('reason').textContent = reason

    const site = policy === 'Remote' && quota === 8 ? 'B' : 'A'
    const list = placementReplay.nodes.filter(row => row[1] === site)
    byId('site').textContent = site + ' 区 · RDMA 域 ' + list[0][2]
    const rows = []
    let total = 0
    for (const [name, , , gpu, cpu, local] of list) {
      const assigned = selected.includes(name)
      const released = name === 'A02' && assigned
      const free = released ? 4 : gpu
      total += free
      const row = document.createElement('div')
      row.className = 'machine-row'
      if (assigned) row.classList.add('chosen')
      const text = document.createElement('b')
      text.textContent = name
      row.append(text)
      for (let i = 0; i < 4; i++) {
        const dot = document.createElement('i')
        dot.setAttribute('aria-hidden','true')
        if (i >= free) dot.className = 'used'
        row.append(dot)
      }
      const summary = document.createElement('span')
      summary.textContent = free + ' GPU · ' + (released ? 16 : cpu) + ' CPU'
      const nic = document.createElement('small')
      nic.textContent = local ? '网卡同域' : '跨 NUMA'
      summary.append(nic)
      row.append(summary)
      rows.push(row)
    }
    byId('inventory').replaceChildren(...rows)
    byId('free').textContent = '放置前空闲 ' + total + ' 卡'
    byId('assignment').textContent = selected.length
      ? selected[0] + ' 接收 rank 0–3，' + selected[1] + ' 接收 rank 4–7。放置后该区还剩 ' + (total - 8) + ' 张空闲卡。'
      : '尚未分配任何 GPU。两个训练 Pod 仍在等待。'
  }
  for (const el of limits) el.addEventListener('click', () => {
    quota = Number(el.dataset.quota)
    policy = 'Wait'
    confirm.checked = false
    render()
  })
  for (const el of choices) el.addEventListener('click', () => {
    if (policy !== el.dataset.policy) confirm.checked = false
    policy = el.dataset.policy
    render()
  })
  confirm.addEventListener('change', render)
  render()
})()
