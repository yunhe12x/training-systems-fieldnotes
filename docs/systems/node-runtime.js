// Two independent decisions. The Socket example binds the primary interface.
function nodePaths(route, transport) {
  const overlay = route === 'overlay'
  const control = ['Pod 0', '主网接口', overlay ? 'VXLAN 隧道' : '原生 IP 路由', 'Pod 1']
  const from = 'rank 0 显存'
  const to = 'rank 4 显存'
  const fabric = 'VF · RDMA'
  if (transport === 'socket') {
    return {
      control,
      tensor: [from, '主机内存', overlay ? '主网 · VXLAN' : '主网 · IP 路由', '主机内存', to],
      channel: 'Socket',
      relationship: overlay ? '两类流量共用 VXLAN 隧道' : '两类流量都走主网的原生 IP 路由',
      evidence: '核对 NCCL 数据通道的 Socket 接口与 Pod 主网是否一致。已分配的 VF 在此例中没有承载梯度。'
    }
  }
  if (transport === 'host') {
    return {
      control,
      tensor: [from, '主机内存', fabric, '主机内存', to],
      channel: 'RDMA',
      relationship: '梯度走独立网卡，仍经主机内存中转',
      evidence: '切换主网只改变会合路径。检查两端的 GPU 与主机拷贝，以及网卡实际读写的缓冲区。单看 RDMA 端口流量无法确认显存直达。'
    }
  }
  return {
    control,
    tensor: [from, fabric, to],
    channel: 'GDR',
    relationship: '两端的网卡都可以直接访问本地显存',
    evidence: '此例假设发送端直接读显存、接收端直接写显存。分别核对两个方向的 GDR 选择与设备拓扑。主网仍负责进程会合。'
  }
}

if (typeof document !== 'undefined') {
  const root = document.querySelector('#paths')
  const controls = root.querySelector('.controls')
  const draw = (selector, labels) => {
    root.querySelector(selector).replaceChildren(...labels.map(label => {
      const item = document.createElement('li')
      item.textContent = label
      return item
    }))
  }
  function render() {
    const { route } = controls.querySelector('[data-route][aria-pressed=true]').dataset
    const { transport } = controls.querySelector('[data-transport][aria-pressed=true]').dataset
    const state = nodePaths(route, transport)
    draw('#control-path', state.control)
    draw('#tensor-path', state.tensor)
    for (const key of ['channel', 'relationship', 'evidence']) {
      root.querySelector('#' + key).textContent = state[key]
    }
  }
  controls.addEventListener('click', event => {
    const button = event.target.closest('button')
    if (!button || button.getAttribute('aria-pressed') === 'true') return
    const group = button.closest('[role=group]')
    group.querySelector('[aria-pressed=true]').setAttribute('aria-pressed', 'false')
    button.setAttribute('aria-pressed', 'true')
    render()
  })
  render()
  controls.hidden = false
}
