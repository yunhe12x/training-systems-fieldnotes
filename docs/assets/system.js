// The arrows show logical dependencies. A box need not be a separate service.
function initSystemMap() {
  const nodes = [
    [
      '数据清单',
      'Manifest',
      '固定这次训练能读取的语料、分片和采样权重。中训练变更配比时保留上一版清单，单独对照各领域的有效 token 占比。',
      '交给组批器',
      'dataset_version, shard_ids, weights, seed',
      'resume',
    ],
    [
      '资源编排',
      'Scheduler',
      '资源到齐后再启动进程，确认节点互联与逻辑分组一致。每次重启分配新的尝试编号，让两次运行的轨迹可以区分。',
      '交给训练引擎',
      'run_id, attempt, world_size, rank_map',
      'straggler',
    ],
    [
      '持久存储',
      'Storage',
      '将分片放入独立版本目录。完整清单发布后，恢复任务才能选择这一版。异步存储积压时限制在途快照，避免占满主机内存。',
      '供恢复任务读取',
      'checkpoint_id, shard_uris, checksums',
      'resume',
    ],
    [
      '样本组批',
      'Batcher',
      '按数据副本分配样本，再打包成模型可以消费的微批。变长序列要携带实际边界，监督微调还需要回答区域的标签掩码。',
      '交给训练引擎',
      'sample_ids, input_ids, cu_seqlens, labels',
      'packing',
    ],
    [
      '训练引擎',
      'Trainer',
      '每个副本按微批完成前向、反向和梯度同步。一次参数更新完成后，模型版本和已消费数据游标一起推进。中训练扩展窗口时，先验证最长微批能否通过峰值显存检查。',
      '交给检查点写入器',
      'step, model, optimizer, rng, data_cursor',
      'context',
    ],
    [
      '检查点',
      'Checkpoint',
      '所有分片对应同一次更新。将可恢复的训练状态交给存储层，等写入完成再把权重版本交给评测。采样端只需要推理权重和配套配置。',
      '供评测和发布读取',
      'step, policy_version, manifest_uri',
      'resume',
    ],
    [
      '打分回放',
      'Replay',
      '将奖励与原始回答对应，标明正常结束、超时或截断。消费时核对策略版本，限制队列长度，并记录过滤原因。图中回放指暂存待消费的轨迹，是否复用由算法决定。',
      '交给组批器',
      'trajectory_id, reward, policy_version, mask',
      'rollout',
    ],
    [
      '策略采样',
      'Rollout',
      '使用已确认加载的策略生成回答，将每个 token 与实际行为概率一起保留。发生版本变更时，已经开始的回答要能追溯到生成它的权重。',
      '交给评分与回放模块',
      'prompt_ids, response_ids, logprobs, version',
      'rollout',
    ],
    [
      '评测发布',
      'Evaluation',
      '把候选权重与基线放在同一个评测集上，统一聊天模板和解码参数。通过任务回归检查后再切换采样器，并记录采样端确认的版本。',
      '交给采样器',
      'policy_version, weights_uri, tokenizer_hash',
      'sft-loss',
    ],
  ]
  const system = document.querySelector('#system')
  const graph = system.querySelector('.graph')
  const info = system.querySelector('.node-info')
  const tabs = document.querySelectorAll('#views button')
  const lab = document.querySelector('#architecture .lab')
  const edges = ['down', 'down', '', 'right', 'right', 'up down', 'up', 'left', 'left']
  function inspect(index) {
    const [title, tag, desc, label, keys, note] = nodes[index]
    const target = NOTES.find((n) => n.id === note)
    info.innerHTML = `<small>${tag.toUpperCase()}</small><h3>${title}</h3>
      <p>${desc}</p><strong>${label}</strong>
      <code>${keys}</code>${target ? `<a href="#note/${target.id}">${target.title} ↗</a>` : ''}`
    graph.querySelectorAll('button').forEach((b, i) => b.setAttribute('aria-pressed', i === index))
  }
  nodes.forEach(([title, tag], i) => {
    const button = document.createElement('button')
    button.className = i >= 6 ? 'online' : ''
    button.innerHTML = `${title}<small>${tag}</small>`
    for (const dir of edges[i].split(' ').filter(Boolean)) {
      const edge = document.createElement('span')
      edge.className = dir
      edge.setAttribute('aria-hidden', 'true')
      edge.innerHTML = '<svg><use href="#arrow"/></svg>'
      button.append(edge)
    }
    button.onclick = () => inspect(i)
    graph.append(button)
  })
  function switchView(open) {
    lab.hidden = open
    system.hidden = !open
    tabs[0].setAttribute('aria-pressed', !open)
    tabs[1].setAttribute('aria-pressed', open)
  }
  tabs[0].onclick = () => switchView(false)
  tabs[1].onclick = () => switchView(true)
  document.addEventListener('click', (e) => {
    if (e.target.closest('#reader a[href="#architecture"]')) switchView(false)
  })
  inspect(4)
}
