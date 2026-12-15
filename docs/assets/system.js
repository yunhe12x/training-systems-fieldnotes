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
      'global_step, policy_version, dcp_metadata, weight_sha256, schema_rev',
      'resume',
      '权重、优化器与数据游标严格同代；支持改变 DP 度时的 DCP 重分片',
      '连续 vs 恢复样本 ID 100% 匹配 · 恢复耗时 < 90 s',
    ],
    [
      '打分回放',
      'Replay',
      '异步执行规则校验器/奖励模型，严格区分正常完成、超时与截断。使用基于信用额度的有界队列施加背压，并监控按长度分桶的轨迹滞后，避免长思维链被版本过滤系统性清洗。',
      '交给组批器',
      'trajectory_id, reward, scorer_ver, policy_version, policy_lag, response_mask',
      'rollout',
      '轨迹携带不可变生成版本号与完整响应掩码；拒绝无界积压',
      'policy_lag p95 ≤ 阈值 · 长短轨迹保留比无偏',
    ],
    [
      '策略采样',
      'Rollout',
      '经 NCCL/IPC 权重热同步接收已确认发布的策略，可选挂载 EAGLE-3 / MTP 草稿模型做推测解码。落盘与训练端采样定义完全一致的逐 token 行为概率，支持半程暂停分段版本标注。',
      '交给评分与回放模块',
      'request_id, policy_version, prompt_ids, response_ids, behavior_logp[]',
      'rollout',
      '零滞后同权重 logp 偏差 p99 < 1.5e-2；草稿拒绝立刻回滚临时 KV 块',
      'p95 ITL 达标 · 推测接受前缀 > 拐点阈值',
    ],
    [
      '评测发布',
      'Evaluation',
      '在锁定版本的黄金评测集、同一聊天模板与解码参数下比对候选策略与基线。校验通过后向采样集群原子推送版本清单，仅在所有 Rollout 实例返回权重指纹 ACK 后开放流量。',
      '交给采样器',
      'policy_version, release_manifest, weights_uri, tokenizer_hash, template_hash',
      'sft-loss',
      '训推共用同一份模板与停止符契约；灰度回退仅在已提交边界切换',
      '复述率 / EOS 截断异常归零 · 回归集无显著掉点',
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
