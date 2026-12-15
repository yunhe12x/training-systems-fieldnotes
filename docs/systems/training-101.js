// Standalone arithmetic used by the four worked examples. No telemetry.
const Training101 = (() => {
  const labels = [[6,5], [2,2], [1,0], [1,0]]
  const mean = values => values.reduce((a,b) => a+b,0) / values.length
  const pairs = n => n * (n + 1) / 2
  function gradients(z) {
    const ratios = labels.map(([n,p]) => p/n)
    const rank = i => (labels[i][1]+labels[i+1][1]) / (labels[i][0]+labels[i+1][0])
    const total = labels.reduce(([an,ap],[n,p]) => [an+n,ap+p],[0,0])
    return [mean(ratios),mean([rank(0),rank(2)]),total[1]/total[0]].map(positive => ({
      positive,
      loss:Math.log1p(Math.exp(z)) - z * positive,
      grad:1 / (1 + Math.exp(-z)) - positive,
    }))
  }
  function budget(frames, size, window) {
    const vision = frames * (size/14)**2
    const full = vision + 512
    const kept = Math.min(window, full)
    const answer = Math.max(0, kept-vision-384)
    return {vision,full,kept,answer,positions:pairs(kept)}
  }
  function mixture(alpha, full) {
    const mix = (video,base) => alpha*video / (alpha*video + (1-alpha)*base)
    return [mix(128,128),mix(full,512),mix(pairs(full),pairs(512))]
  }
  function chunk(start) {
    const steps = Math.min(16,40-start)
    return {steps,denominator:steps*14,future:start+12,hasFuture:start+12 < 40}
  }
  return {labels,gradients,budget,mixture,chunk}
})()
if (typeof document !== 'undefined') {
  const id = name => document.getElementById(name)
  const set = (name,value) => { id(name).textContent = value }
  const count = n => n.toLocaleString('en-US')
  const pct = n => (100*n).toFixed(1) + '%'
  document.querySelectorAll('.math').forEach(el => {
    if(window.katex) katex.render(el.textContent,el,{displayMode:true,throwOnError:true})
  })

  for(const element of document.querySelectorAll('[data-batch]')) {
    const [n,ones]=Training101.labels[Number(element.dataset.batch)]
    element.setAttribute('role','img')
    element.setAttribute('aria-label',n+' 个有效标签，'+ones+' 个正例')
    for(let i=0;i<6;i++){
      const mark=document.createElement('i')
      mark.className = i>=n ? '' : i<ones ? 'one' : 'zero'
      element.append(mark)
    }
  }
  const slider = id('logit')
  function showGradient() {
    const z = Number(slider.value)
    const rows = Training101.gradients(z)
    set('z-current',z.toFixed(2))
    id('gradient-results').innerHTML = rows.map(({loss,grad},i) =>
      '<tr><th scope="row">'+['微批','副本','有效目标'][i]+'</th><td>'+loss.toFixed(4)+'</td><td>'+
      (grad>0?'+':'')+grad.toFixed(4)+'</td><td>'+(grad<0?'↑ 增':'↓ 减')+'</td></tr>'
    ).join('')
    const opposite = rows.slice(0,2).some(row=>Math.sign(row.grad)!==Math.sign(rows[2].grad))
    set('gradient-story', (z===0?'三个损失值完全相同。':'')+
      (opposite ? '归约单位改变了更新方向。' : '此时三种更新同向，但幅度不同。')+
      '按有效目标等权时，正例占 70%，本步会'+(rows[2].grad<0?'提高':'降低')+'正例概率。')
  }
  slider.oninput = showGradient
  id('reset-z').onclick = () => {slider.value=0;showGradient()}
  showGradient()

  const choices = document.querySelectorAll('[data-control]')
  const read = key => {
    const b = document.querySelector('[data-control="'+key+'"] [aria-pressed=true]')
    return Number(b.value || b.textContent)
  }
  function showVision() {
    const W=read('window')
    const data=Training101.budget(read('frames'),read('resolution'),W)
    set('full-input',count(data.full)+' / '+count(W))
    set('attn-pairs',count(data.positions))
    set('answer-count',data.answer+' / 128')
    const blocks = [Math.min(data.vision,W),Math.max(0,Math.min(W-data.vision,384)),data.answer]
    Array.from(id('ribbon').children).forEach((segment,i)=>{ segment.style.width=pct(blocks[i]/W) })
    set('vision-story',count(data.vision)+' 个视觉位置。'+(data.answer===128?
      '完整回答留在窗口中，还剩 '+count(W-data.full)+' 个位置。':
      data.answer===0?'回答已经全部被裁掉，不能作为有效文本监督。':'回答被部分截断，检查关键结论和结束符是否还在。'))
    const alpha=Number(id('mix').value)/100
    const shares=Training101.mixture(alpha,data.full)
    set('mix-value',Math.round(alpha*100)+'%')
    id('shares').innerHTML=shares.map((s,i)=>'<div><span>'+['有效目标','输入位置','注意力位置对'][i]+
      '</span><b>'+pct(s)+'</b><div><i style="width:'+pct(s)+'"></i></div></div>').join('')
    set('mix-story','视频贡献 '+pct(shares[0])+' 的监督目标，却占可见位置对的 '+pct(shares[2])+
      '。'+(data.full>W?'当前完整视频超出窗口，本图只核算准入前的预算。':'相同的样本比例无法代表相同的计算成本。'))
  }
  choices.forEach(group=>{
    const buttons=[...group.querySelectorAll('button')]
    for(const button of buttons) {
      if(!button.hasAttribute('aria-pressed'))button.setAttribute('aria-pressed','false')
      button.onclick=()=>{
        for(const b of buttons) b.setAttribute('aria-pressed',String(b===button))
        showVision()
      }
    }
  })
  id('mix').oninput=showVision
  showVision()

  function showChunk() {
    const start=Number(id('start-step').value)
    const {steps,denominator,future,hasFuture}=Training101.chunk(start)
    set('start-at','t = '+start)
    id('chunk-strip').replaceChildren(...Array.from({length:16},(_,i)=>{
      const mark=document.createElement('span')
      if(i<steps)mark.className='active'
      if(i===12)mark.classList.add('future')
      mark.textContent=i<steps ? start+i : '×'
      return mark
    }))
    set('act-valid',steps+' × 14 = '+denominator)
    set('act-story',(16-steps)+' 个时间步只用于补齐形状。若误除以 224，本行有效动作的权重会变成正确值的 '+pct(steps/16)+'。')
    set('future-valid','t + 12 = '+future+(hasFuture?' · 有效':' · 越界'))
    set('future-story',hasFuture?'可取到真实未来帧，视觉损失参与更新。':'本样本的视觉项权重为零，仍保留有效动作。')
  }
  id('start-step').oninput=showChunk
  showChunk()
}
