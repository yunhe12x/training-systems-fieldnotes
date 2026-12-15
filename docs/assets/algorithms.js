// Independent thought experiments. Each parameter changes one dimension of the workload.
const algorithmCases = {
  zero: {
    reject: '若冻结视觉骨干后首次更新峰值不变，而减半图像长度立即下降，就先回看激活与工作区。只加深 ZeRO 分片可能增加取参等待。',
    question: 'AdamW 更新一次，每卡要保留几份状态？',
    scenario: '双臂插接 · 从只训动作头改为解冻视觉骨干。前向和反向都能通过，第一次更新才显存不足。先核对新增的可训练参数和矩估计，再决定切分哪类状态。',
    example: ['DeepSpeed 分片源码', 'systems/sources.html?framework=deepspeed#shard'],
    math: '每个参数都要追踪梯度的一阶矩 m 和二阶矩 v。这里再保留一份 FP32 主权重，三者共 12 字节，另有 BF16 权重和梯度共 4 字节。',
    runtime: 'ZeRO 逐级切分优化器状态、梯度和权重。框架要知道每个分片属于谁，何时聚合梯度，何时为下一层取齐参数。',
    check: '固定起始权重与同一批样本，执行一步 AdamW。重组分片，逐层核对主权重、m 和 v，再恢复断点重复一次。',
    chapter: ['查看显存与通信推导', 'systems/fabric.html#deepspeed'],
    source: ['ZeRO 论文', 'https://arxiv.org/abs/1910.02054'],
    label: '切换状态分片阶段',
    model: '10 亿个参数，8 个数据副本。按所选阶段均分需要切片的状态。十进制 GB，只估算常驻模型状态，暂不计激活与通信缓冲。',
    options: ['DDP', 'ZeRO-1', 'ZeRO-2', 'ZeRO-3'],
    initial: 1,
    names: ['常驻状态 / 卡', '其中主权重与矩 / 卡'],
    calculate(stage) {
      const optimizer = stage >= 1 ? 12 / 8 : 12
      const gradients = stage >= 2 ? 2 / 8 : 2
      const weights = stage >= 3 ? 2 / 8 : 2
      return [
        (weights + gradients + optimizer) + ' GB',
        optimizer + ' GB',
        [
          '每个副本保留完整的模型状态。先看优化器状态占比，再决定优先切哪一类。',
          '每卡只更新自己负责的主权重分片，更新后各卡要取得完整的低精度参数。',
          '再用 ReduceScatter 把梯度交给对应分片。峰值仍与梯度桶的生命周期有关。',
          '权重也按 8 份存放。计算前按层聚集，预取过早会让多个完整参数同时驻留。',
        ][stage],
      ]
    },
  },
  gqa: {
    reject: '若头数减到四分之一，通信算子的输入字节数却没变，先找传输前的 repeat 或布局展开。若字节已下降而步时不变，检查通信是否原本就被计算覆盖。',
    question: '查询头共享 K/V，跨卡传输会少多少？',
    scenario: '击球视频 · 要同时看到起点、碰撞和停球位置，输入变长，开始跨卡切分序列。比较两种模型配置时，在通信前检查 K/V 的实际形状。已有模型的头数不能随意改动。',
    example: ['Megatron 上下文并行', 'systems/sources.html?framework=megatron#context'],
    math: '分组查询注意力让多组查询共用键和值。32 个查询头配 H 个 K/V 头时，每组有 32 / H 个查询头。',
    runtime: '上下文并行可交换紧凑的 K、V 张量。单块形状均为 [1, 8192, H, 128]。如果通信前先展开到 32 个头，节省的字节就会消失。',
    check: '用相同的分组权重构造显式重复 K/V 的参考实现，对照紧凑内核的输出和梯度。反向要将共享头的各路梯度相加。',
    chapter: ['查看长序列显存', '#note/context'],
    source: ['GQA 论文', 'https://arxiv.org/abs/2305.13245'],
    label: '改变 K/V 头数',
    model: '单层、一个 8K 块、BF16，每头 128 维，无张量并行。只算一次原始 K/V 块载荷，未乘交换轮数。',
    options: ['32', '16', '8', '4'],
    initial: 2,
    names: ['单个 K/V 块', '每组查询头'],
    calculate(i) {
      const heads = Number(this.options[i])
      const bytes = 2 * 8192 * heads * 128 * 2
      return [
        bytes / (1024 ** 2) + ' MiB',
        32 / heads,
        heads === 32
          ? '32 个查询头各自使用一对 K/V 头，作为普通多头注意力的载荷基准。'
          : '紧凑载荷是普通多头注意力的 1/' + (32 / heads) + '。查询头数没变，端到端耗时还要看计算能否覆盖通信。',
      ]
    },
  },
  moe: {
    reject: '若最慢卡总是拥有最多输入帧，专家接收量却均衡，先按视觉长度重新组批。路由修正只有在专家负载与等待一起下降时才有依据。',
    question: 'MoE 路由偏斜时，为什么有卡在等？',
    scenario: '混合语料 · 假设在稀疏模型中加入大量格式相似的场地问答，同一批的视觉 token 可能集中路由到少数专家。对照打散前后的专家直方图和最慢卡耗时，检查偏斜是否与组批有关。',
    example: ['核算领域配比', 'systems/training-101.html#mixture'],
    math: '每个 token 选择得分最高的 k 个不同专家，按路由权重合并输出。若不丢弃 token，分配次数等于 token 数乘 k。',
    runtime: '按专家编号打包输入，All-to-All 分发到专家所在卡。按接收量安排缓冲，返回后用逆置换对齐原 token。最忙的卡会拉长同步等待。',
    check: '固定专家和路由结果，逐项核对发送与接收计数。再用单机逐专家执行，比较合并输出与输入梯度，覆盖空专家和热点专家。',
    chapter: ['查看多卡等待时间线', '#note/straggler'],
    source: ['Megatron Core 文档', 'https://docs.nvidia.com/megatron/moe'],
    label: '改变路由 top-k',
    model: '4,096 个 token，8 个专家各占一张卡。构造极端偏斜，让每个 token 都选择同一个热门专家，其余名额分给其他专家。',
    options: ['1', '2', '4', '8'],
    initial: 1,
    names: ['每专家平均分配量', '最忙专家 / 均值'],
    calculate(i) {
      const k = Number(this.options[i])
      return [
        (4096 * k / 8).toLocaleString('en-US'),
        8 / k + '×',
        '热门专家处理 4,096 次，总计 ' + (4096 * k).toLocaleString('en-US') +
          ' 次分配。增大 k 会抬高总计算量。分配次数包括本地路由，实际跨卡字节需另计。',
      ]
    },
  },
  rope: {
    reject: '先固定第二条文档，只改第一条。若第二条输出也变了，优先检查跨文档可见性。一个连续样本只在分块后变化，才进一步查位置偏移和旋转表。',
    question: '长文切块以后，两个相邻 token 还相邻吗？',
    scenario: '轨迹回放 · 把一次击球的连续帧展平成一维序列，碰撞前后恰好分在两张卡。用相邻位置测试跨卡编号，再拼接另一场击球测试遮罩。这里采用一维 RoPE。',
    example: ['视频窗口实验', 'systems/training-101.html#visual-budget'],
    math: 'RoPE 依位置旋转查询和键。在同一套频率下，两者点积中的相对旋转由位置差 p − q 决定。跨卡切块不应改变这个差值。',
    runtime: '沿序列切分时，position_ids 要跟随原 token 到对应分片，按原位置索引旋转表。要区分同篇文章的分块和不同文档的打包边界。',
    check: '固定旋转频率和权重，同一篇文档分别整段运行和分块运行。对照边界两侧的注意力分数、logits 和梯度，再单测独立文档之间的掩码。',
    chapter: ['查看文档边界实验', '#note/packing'],
    source: ['RoFormer 论文', 'https://arxiv.org/abs/2104.09864'],
    label: '选择同一篇文档的分块长度',
    model: '查询在第二块的首位，键在第一块的末位。以零为起点，比较沿用原位置和错误地把第二块重新从零编号。',
    options: ['1K', '4K', '8K', '16K'],
    initial: 1,
    names: ['原序列位置差', '错误重置后的位置差'],
    calculate(i) {
      const length = parseInt(this.options[i], 10) * 1024
      return [
        1,
        (1 - length).toLocaleString('en-US'),
        '原位置差为 ' + length + ' − ' + (length - 1) +
          '。若第二块从零开始，跨块位置关系就变了，即使每一块内部的相对距离依旧正确。',
      ]
    },
  },
}

function initAlgorithms() {
  const get = (id) => document.getElementById('alg-' + id)
  const choices = get('choices').querySelectorAll('button')
  const params = get('params')
  function selectCase(key) {
    const example = algorithmCases[key]
    for (const button of choices) button.setAttribute('aria-pressed', button.dataset.alg === key)
    for (const field of ['question', 'scenario', 'math', 'runtime', 'check', 'label', 'model', 'reject']) {
      get(field).textContent = example[field]
    }
    for (const target of ['chapter', 'example', 'source']) {
      const [label, href] = example[target]
      get(target).textContent = label + (href.startsWith('#') ? ' →' : ' ↗')
      get(target).href = href
    }
    get('name-a').textContent = example.names[0]
    get('name-b').textContent = example.names[1]
    function update(i) {
      const [a, b, effect] = example.calculate(i)
      get('value-a').textContent = a
      get('value-b').textContent = b
      get('effect').textContent = effect
      for (const [n, button] of [...params.children].entries()) {
        button.setAttribute('aria-pressed', i === n)
      }
    }
    params.replaceChildren(...example.options.map((label, i) => {
      const button = document.createElement('button')
      button.type = 'button'
      button.textContent = label
      button.addEventListener('click', () => update(i))
      return button
    }))
    update(example.initial)
  }
  for (const button of choices) button.addEventListener('click', () => selectCase(button.dataset.alg))
  selectCase('zero')
}
