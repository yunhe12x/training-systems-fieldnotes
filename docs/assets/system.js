// The arrows show logical dependencies. A box need not be a separate service.
function initSystemMap() {
  const nodes = [
    [
      '数据清单',
      'Manifest',
      '以不可变快照（Snapshot + Manifest SHA-256）锁定可见语料、分片偏移与阶段配比。中训练调整领域权重时保留上版快照，按真实有效 token 而非文档篇数核算贡献占比。',
      '交给组批器',
      'snapshot_id, manifest_sha256, shard_uris[], mix_weights, mix_seed',
      'resume',
      '快照内容不可变；配比统计扣除截断与 padding 后的有效 token',
      '对象校验失败率 = 0 · 来源配比漂移 < 0.2%',
    ],
    [
      '资源编排',
      'Scheduler',
      '校验节点驱动、SDK、NIC 固件、PCIe 速率与 NVLink 健康度后才合流启动。按机架与 NUMA 亲和性下发逻辑 rank 映射，每次故障重启递增 attempt 号以隔离新旧追踪日志。',
      '交给训练引擎',
      'run_id, attempt, world_size, rank_map, domain_capabilities, nic_hca_list',
      'straggler',
      'Preflight 门禁全绿才起训；异常卡自动隔离并触发降级拓扑重算',
      '启动自检 < 45 s · SM 降频节点拦截率 100%',
    ],
    [
      '持久存储',
      'Storage',
      '采用「写临时目录 → fsync → 校验清单 → 原子发布」两阶段提交。异步落盘由独立字节令牌桶限速，防止检查点写突发打满共享并行文件系统带宽并拖垮训练读流。',
      '供恢复任务读取',
      'checkpoint_id, staging_uri -> committed_manifest, shard_crc32c[]',
      'resume',
      '仅暴露已通过全分片校验的代次；在途异步写盘并发严格 ≤ 1',
      '异步写盘暴露阻塞 < 2 s · 读尾延迟波动 < 10%',
    ],
    [
      '样本组批',
      'Batcher',
      '按 (dp_rank, worker_id) 确定性切分逻辑槽位，执行长度分桶与无填充变长打包。通过显式边界索引与重置后的位置编码杜绝跨文档泄漏，并在页锁定双缓冲内完成 H2D 异步搬运。',
      '交给训练引擎',
      'sample_ids[], input_ids, position_ids, varlen_offsets, labels, ack_cursor',
      'packing',
      '文档 B 打包与独立运行 logits 等价；禁止全 -100 空监督微批进入反传',
      'fetch_wait_ms p99 < 3 ms · 有效 token 利用率 > 96%',
    ],
    [
      '训练引擎',
      'Trainer',
      '在 4D 并行与异构域内编排前向、反向、静态梯度桶归约与选择性重计算。在 optimizer.step() 边界原子推进权重版本与已消费数据游标，并记录每微批峰值显存与分配器重试数。',
      '交给检查点写入器',
      'global_step, model_shards, fp32_optim, rng_states, consumed_cursor',
      'context',
      '跨后端归约统一 FP32 累加；全局 found_inf 全集群同步一致跳步',
      'step p99/p50 ≤ 1.08 · num_alloc_retries = 0',
    ],
    [
      '检查点',
      'Checkpoint',
      '统一封装模型权重、FP32 优化器状态、GradScaler / FP8 amax 历史、逐 rank RNG 与精确数据消费水位。先完成 GPU→Pinned Host 同步拷贝（防更新撕裂），再交后台刷盘与权重发布。',
      '供评测和发布读取',
      'global_step, snapshot_id, dcp_metadata, weight_sha256, schema_rev',
      'resume',
      '权重、优化器与数据游标严格同代；支持改变 DP 度时的 DCP 重分片',
      '连续 vs 恢复样本 ID 100% 匹配 · 恢复耗时 < 90 s',
    ],
    [
      '语料配比',
      'Mixture',
      '将领域样本和通用语料的配比转换为有效 token 预算。按文档篇数混合时，长度更大的来源会获得额外权重。每次调整都生成独立的配比版本。',
      '交给组批器',
      'source_id, mixture_version, token_quota, length_buckets',
      'packing',
      '按来源统计打包后参与损失计算的 token，保证文档注意力隔离',
      '监控实际领域占比和目标配额的偏差，按长度区间拆分',
    ],
    [
      '窗口选择',
      'Curriculum',
      '根据短文回归和长文评测结果决定是否进入下一个长度档。先固定语料配比，单独改变长度，以便识别扩展窗口带来的影响。',
      '交给配比与分桶模块',
      'context_length, max_pairs, cp_degree, global_token_budget',
      'context',
      '扩展窗口时记录每一步的输入预算，重新检查单卡激活和梯度累积',
      '各流水线级的峰值显存、有效吞吐、分桶后位置对数的尾差',
    ],
    [
      '回归评测',
      'Evaluation',
      '对已提交的检查点同时做通用语料与领域语料的损失评测。按输入长度和关键信息位置拆开统计检索命中率，再与同一份起始检查点比较。',
      '用于下一轮窗口决策',
      'checkpoint_id, eval_manifest, validation_loss, retrieval_by_position',
      'hetero-sync',
      '固定分词器、语料与评测协议，区分领域适应和精度漂移',
      '分桶检索结果、通用验证集损失及混训与同构参考路径的差异',
    ],
  ]
  const system = document.querySelector('#system')
  const graph = system.querySelector('.graph')
  const info = system.querySelector('.node-info')
  const tabs = document.querySelectorAll('#views button')
  const lab = document.querySelector('#architecture .lab')
  const edges = ['down', 'down', '', 'right', 'right', 'up down', 'up', 'left', 'left']
  function inspect(index) {
    const [title, tag, desc, label, keys, note, invariant, slo] = nodes[index]
    const target = NOTES.find((n) => n.id === note)
    info.innerHTML = `<small>${tag.toUpperCase()}</small><h3>${title}</h3>
      <p>${desc}</p>
      <div class="node-guards">
        <div><span>工程不变量</span><p>${invariant}</p></div>
        <div><span>关键观测与门禁</span><p>${slo}</p></div>
      </div>
      <strong>${label} · 接口契约</strong>
      <code>${keys}</code>${target ? `<a href="#note/${target.id}">关联排障手记 · ${target.title} ↗</a>` : ''}`
    graph.querySelectorAll('button').forEach((b, i) => b.setAttribute('aria-pressed', i === index))
  }
  nodes.forEach(([title, tag], i) => {
    const button = document.createElement('button')
    button.className = i >= 6 ? 'feedback' : ''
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
  return () => switchView(false)
}
