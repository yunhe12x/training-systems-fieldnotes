// Each pair describes free, disjoint GPU devices on NUMA 0 and NUMA 1.
// One worker per host, one container per worker, all non-GPU requests fit.
const Placement = (() => {
  const snapshots = {
    fragment: [[4, 0], [2, 0], [2, 0]],
    split: [[4, 0], [2, 2], [0, 0]],
    aligned: [[4, 0], [4, 0], [0, 0]],
  }

  function inspect(layout, admitted, permit) {
    const nodes = snapshots[layout]
    const fit = nodes.filter(([a, b]) => a + b >= 4).length
    const aligned = nodes.filter(([a, b]) => Math.max(a, b) >= 4).length
    let step
    if (!admitted) step = 'queue'
    else if (fit < 2) step = permit ? 'wait' : 'partial'
    else if (aligned < 2) step = 'topology'
    else step = 'runtime'
    return { nodes, fit, aligned, step }
  }

  return { inspect }
})()

if (typeof document !== 'undefined') {
  const messages = {
    queue: ['01　/　Workload', 'Job 还在等队列准入', '假定由队列管理的 Job 仍然挂起。即使节点都合适，也要先查看队列配额与附加检查。此时没有两个训练 Pod 可供调度。', '#api'],
    wait: ['02　/　Filter → Permit', '一个 Pod 等待，另一个无处可放', 'A01 可以预留。A02 和 A03 都无法满足 4 卡请求。若一直等不到第二个成员，首个成员在 Permit 超时后将触发 Unreserve。', '#gang'],
    partial: ['02　/　Filter', 'A01 可以先绑定，另一个 Pod 仍在排队', '未启用成组等待时，首个 Pod 可以独自占用 4 张卡。即使它的 4 个进程都启动，固定 8 个 rank 的训练也无法开始。', '#scheduler'],
    topology: ['03　/　Topology Manager', '两台可绑定，A02 在节点准入时失败', 'A02 的 4 张卡分在两个 NUMA 节点上。单个容器无法得到同一 NUMA 的 4 张卡。即使调度器同时放行两个成员，节点仍会独立检查。', '#kubelet'],
    runtime: ['04　/　CRI', '两台都满足 GPU 拓扑，继续查容器启动', 'A01 与 A02 各有一个 NUMA 节点能提供 4 张卡。下一步检查两个沙箱、容器启动结果和同轮 8 个 rank 的会合记录。', '#cri'],
  }
  const get = id => document.getElementById(id)
  const layouts = document.querySelectorAll('[data-layout]')
  const paint = count => '<span class="gpu-pool"><i aria-hidden="true">' + '<i></i>'.repeat(count) + '</i>' + count + '</span>'

  function refresh() {
    const selected = document.querySelector('[data-layout][aria-pressed=true]').dataset.layout
    const state = Placement.inspect(selected, get('admitted').checked, get('permit').checked)
    const [phase, verdict, why, anchor] = messages[state.step]
    get('nodes').innerHTML = state.nodes.map(([a, b], i) =>
      '<div class="node-grid"><b>A0' + (i + 1) + '</b>' + paint(a) + paint(b) +
      '<strong>' + (a + b) + '</strong></div>'
    ).join('')
    get('counts').textContent = '单机总量达标 ' + state.fit + ' 台，单 NUMA 达标 ' + state.aligned + ' 台。'
    get('phase').textContent = phase
    get('verdict').textContent = verdict
    get('why').textContent = why
    get('follow').setAttribute('href', anchor)
  }
  for (const button of layouts) {
    button.addEventListener('click', () => {
      for (const item of layouts) item.setAttribute('aria-pressed', String(item === button))
      refresh()
    })
  }
  for (const id of ['admitted', 'permit']) get(id).addEventListener('change', refresh)
  refresh()
  get('placement').hidden = false
}
