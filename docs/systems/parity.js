// Read-only CPU observations. The browser never trains a model.
(() => {
  const data = parityData
  const el = id => document.getElementById(id)
  for (const node of document.querySelectorAll('.formula')) {
    if (window.katex) katex.render(node.textContent, node, {displayMode:true})
  }
  const tests = {
    defaults:['保留两边标准差的默认值 · FP64，JAX 使用 JIT。','std','先看标准差，再看梯度的符号','策略头和价值头共享参数。第一步的策略损失恰好为零，却仍有梯度。两种分母改变了策略头的贡献，让两个头相加后的符号翻转。'],
    aligned:['仅改变 JAX 的 ddof，统一使用样本标准差 · FP64，JIT。','std','同一批输入，统一统计口径','两条曲线在这个比例下重合。观察原始数值仍能发现末位差异。这组数据足以解释上一个反例，不需要改变学习率。'],
    eager:['统一分母、FP64，移除 JAX 更新函数外层的 jit。','loss','一个只改变执行方式的对照','与统一分母组比较。去掉外层 JIT 没有复现最初的梯度翻转。单个 JAX 原语仍可通过编译后端执行。'],
    fp32:['两边改用 FP32，标准差定义、模型与超参保持一致，JAX 使用 JIT。','theta','先确定数值误差的尺度','对照 FP64 同口径组。这里的差异比统计定义造成的偏差小得多。实验仅覆盖这台机器的 CPU 路径。'],
    epsilon:['FP64 且统一分母。只将 Optax 的 eps=1e−8 改为 eps=0、eps_root=1e−8。','update','第一步从分母开始不同','梯度相同，参数增量已经不同。查看原始数值中的二阶矩，再把 ε 分别放在平方根内和外。这里主动改变了优化器配置。'],
    restart:['FP64 且统一分母。第八步后清空 Optax 状态，保留当前权重。','step','第九步的计数分别是 9 和 1','把滑块从第八步推到第九步。首先核对本步的梯度，再看更新计数、两个矩和参数增量。下一步输入的权重也随之分离。']
  }
  const fields = [
    ['std','优势标准差'],['adv','优势 Ã₀'],['ratio','比率 r₀'],['actor','策略损失'],['critic','价值损失项'],
    ['loss','总损失'],['grad','梯度 g₀'],['step','矩更新次数'],['m','一阶矩 m₀'],['v','二阶矩 v₀'],['update','增量 Δθ₀'],['theta','权重 θ₀']
  ]
  let mode = 'defaults'
  const arr = x => Array.isArray(x) ? x : [x]
  const maxDiff = (a,b) => Math.max(...arr(a).map((n,i)=>Math.abs(n-arr(b)[i])))
  const fmt = n => n === 0 ? '0' : Math.abs(n) < .01 ? n.toExponential(4) : n.toFixed(7)
  const vector = xs => '[' + xs.join(', ') + ']'
  const first = () => mode === 'restart' ? 9 : 1

  function plot(a,b,i) {
    const svg = el('curves')
    const x = k => 59 + k * 23.25
    const y = v => 111 - (v-.125) * 4750
    const line = (a,b,c,d,stroke) => '<line x1="'+a+'" y1="'+b+'" x2="'+c+'" y2="'+d+'" stroke="'+stroke+'"/>'
    const text = (a,b,t,anchor='middle') => '<text x="'+a+'" y="'+b+'" text-anchor="'+anchor+'">'+t+'</text>'
    let out = ''
    for (const v of [.105,.115,.125,.135,.145]) {
      out += line(59,y(v),431,y(v),v===.125?'#577582':'#223345') + text(49,y(v)+4,v.toFixed(3),'end')
    }
    for(const k of [0,4,8,12,16]) out+=text(x(k),229,k)
    out += line(x(i),12,x(i),210,'#b9c9d7')
    for (const [trace,color,dash] of [[a,'#52dfc0',''],[b,'#ffbd71','7 5']]) {
      const vals = [data.inputs.theta0[0], ...trace.map(row => row.theta[0])]
      const coords = vals.map((v,k)=>x(k)+','+y(v)).join(' ')
      out += '<polyline points="'+coords+'" stroke="'+color+'" fill="none" stroke-width="3" stroke-dasharray="'+dash+'"/>'
      out += '<circle cx="'+x(i)+'" cy="'+y(vals[i])+'" r="'+(dash?3:6)+'" fill="'+color+'"/>'
    }
    svg.innerHTML=out
  }

  function show(){
    const i = Number(el('time').value)
    const A = mode==='fp32'? data.torch32 : data.torch64
    const B = data.cases[mode]
    const a = A[i-1], b=B[i-1]
    const [desc,mark,title,detail] = tests[mode]
    for(const bt of document.querySelectorAll('[data-test]'))bt.setAttribute('aria-pressed',bt.dataset.test===mode)
    el('step').textContent=i+' / '+data.steps
    el('prev').disabled = i===1
    el('next').disabled = i===data.steps
    el('description').textContent=desc
    el('cause').textContent=title
    el('finding').textContent=detail
    const peak = Math.max(...A.map((row,n) => maxDiff(row.theta,B[n].theta)))
    el('peak').textContent='本步最大参数差 '+maxDiff(a.theta,b.theta).toExponential(3)+'　/　16 步峰值 '+peak.toExponential(3)
    el('tensors').tBodies[0].innerHTML=fields.map(([k,name])=>{
      const value = row=>k==='step'? row[k] : fmt(arr(row[k])[0])
      return '<tr class="'+(k===mark?'focus':'')+'"><th scope="row">'+name+'</th><td>'+value(a)+'</td><td>'+value(b)+'</td></tr>'
    }).join('')
    el('raw').textContent=fields.map(([k,n])=>k+'\n  torch  '+JSON.stringify(a[k])+'\n  jax    '+JSON.stringify(b[k])+'\n  |Δ|max '+maxDiff(a[k],b[k])).join('\n\n')
    plot(A,B,i)
  }

  function probe(index) {
    const sample=data.vjp[index]
    for(const button of document.querySelectorAll('[data-vjp]'))button.setAttribute('aria-pressed',Number(button.dataset.vjp)===index)
    el('vectors').innerHTML=[['output','两边的前向 y'],['g','上游 g'],['late','PyTorch · 晚追踪'],['early','PyTorch · 先追踪'],['jax','JAX · vjp'],['analytic','解析式']].map(([key,name])=>'<div data-signal="'+key+'"><span>'+name+'</span><b>'+vector(sample[key])+'</b></div>').join('')
    el('v-result').textContent='晚追踪的最大误差 '+maxDiff(sample.late,sample.analytic)+'　/　修正后 '+maxDiff(sample.early,sample.analytic)
    el('v-reason').textContent = index===0?'t 为零，速度分支被乘以零。即使丢掉这条梯度路径也能通过测试，换一个非零时间点再试。':'前向输出相同。晚追踪只保留 g，提前开启追踪后两个分量都与解析式和 JAX 一致。'
  }

  function change(key) {mode=key;el('time').value=first();show()}
  for(const bt of document.querySelectorAll('[data-test]'))bt.onclick=()=>change(bt.dataset.test)
  for(const bt of document.querySelectorAll('[data-jump]'))bt.onclick=()=>change(bt.dataset.jump)
  for(const bt of document.querySelectorAll('[data-vjp]'))bt.onclick=()=>probe(Number(bt.dataset.vjp))
  el('time').oninput=show
  el('prev').onclick=()=>{el('time').stepDown();show()}
  el('next').onclick=()=>{el('time').stepUp();show()}
  el('first').onclick=()=>change(mode)
  el('digest').textContent=data.sha256
  change('defaults')
  probe(2)
})()
