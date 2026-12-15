// Each source path is relative to the pinned GitHub repository. Line ranges are inclusive.
const frameworks = {
  megatron: { name: 'Megatron Core 0.14.0', tree: 'NVIDIA/Megatron-LM/blob/23e00ed0963c35382dfe8a5a94fb3cda4d21e133' },
  deepspeed: { name: 'DeepSpeed 0.18.3', tree: 'deepspeedai/DeepSpeed/blob/6eb98aaf03419d1a3a608b0955eb3eae5ad2dc27' },
  fsdp2: { name: 'PyTorch 2.8.0', tree: 'pytorch/pytorch/blob/ba56102387ef21a3b04b357e5b183d48f0afefc7' },
}

const files = {
  gpt: 'pretrain_gpt.py',
  sched: 'megatron/core/pipeline_parallel/schedules.py',
  ddp: 'megatron/core/distributed/distributed_data_parallel.py',
  grad: 'megatron/core/distributed/finalize_model_grads.py',
  comm: 'megatron/core/distributed/param_and_grad_buffer.py',
  optim: 'megatron/core/optimizer/distrib_optimizer.py',
  batch: 'megatron/core/utils.py',
  te: 'megatron/core/extensions/transformer_engine.py',
  data: 'megatron/core/parallel_state.py',
  save: 'megatron/training/checkpointing.py',
  engine: 'deepspeed/runtime/engine.py',
  dsreduce: 'deepspeed/runtime/comm/coalesced_collectives.py',
  stage3: 'deepspeed/runtime/zero/stage3.py',
  stage12: 'deepspeed/runtime/zero/stage_1_and_2.py',
  coord: 'deepspeed/runtime/zero/partitioned_param_coordinator.py',
  seq: 'deepspeed/sequence/layer.py',
  shard: 'torch/distributed/fsdp/_fully_shard/_fully_shard.py',
  group: 'torch/distributed/fsdp/_fully_shard/_fsdp_param_group.py',
  coll: 'torch/distributed/fsdp/_fully_shard/_fsdp_collectives.py',
  cp: 'torch/distributed/tensor/experimental/_attention.py',
  write: 'torch/distributed/checkpoint/state_dict_saver.py',
  load: 'torch/distributed/checkpoint/state_dict_loader.py',
  state: 'torch/distributed/checkpoint/state_dict.py',
  fsdpparam: 'torch/distributed/fsdp/_fully_shard/_fsdp_param.py',
}

const problems = {
  loss: {
    question: '图文混训时，同一批样本为什么得到不同梯度？',
    example: '沿用训练公式页的二分类例子。两卡各累积两个微批，A 卡有 6、2 个有效标签，其中正例 5、2 个。B 卡有 1、1 个有效标签，均为负例。初始 logit 为 0，四个微批均值直接平均会把梯度从 −0.2 翻到 +1/24。',
    formula: 'L = Σ Sᵣₘ / N　　N = Σ nᵣₘ = 10　　∂L/∂z = (5 − 7) / 10',
    meaning: 'Sᵣₘ 是副本 r、微批 m 的有效 token 损失之和，nᵣₘ 是其有效数量。假设纯 DP、完整累积窗口、无辅助损失。下列缩放均以这个窗口的全局 N 已知或可获得为前提。',
    check: '把相同的四个微批拼到单卡上求一次梯度，先对照归一化前的总和，再对照裁剪前的梯度。全局 N 为零时，各卡统一跳过本轮更新。',
    lab: ['复算这十个标签的梯度', 'training-101.html#gradient'],
    paths: {
      megatron: {
        title: '把除法延后到梯度汇总',
        choice: '阅读 GPT 训练入口的三元组分支。开启 calculate_per_token_loss 时，每个微批保留损失和，DDP 不再额外取均值，最后按 1 / 10 缩放汇总梯度。关闭时，调度器会先除以本地目标数和微批数。',
        lines: [
          ['gpt',244,246,'loss_func','将逐 token 损失乘掩码后求和。'],
          ['gpt',279,282,'num_tokens','把掩码计数与可反传损失一同传出，日志统计量单独脱离计算图。'],
          ['sched',235,246,'forward_step_calc_loss','先辨别返回值个数，再检查逐 token 开关。两项返回值走另一条兼容路径。'],
          ['ddp',337,343,'gradient_scaling_factor','逐 token 模式要求关闭集合通信内的平均，梯度预缩放因子为 1。'],
          ['grad',461,474,'finalize_model_grads','流水线广播计数，在 DP 与 CP 联合组中求和，再用其倒数缩放。'],
        ],
      },
      deepspeed: {
        title: '把两次隐含缩放列进公式',
        choice: '本例走 Engine 输出钩子与 ZeRO-3 常规 ReduceScatter 路径。若梯度先除以累积步数 2、再除以 DP 数 2，则每个微批可传入 Sᵣₘ × 4 / 10。若外层训练器已做校正，重复乘 4 又会放大梯度。',
        lines: [
          ['engine',2232,2240,'register_output_backward_hooks','Engine 包住模块输出，注册反向传播前的逐张量处理。'],
          ['engine',2359,2360,'_backward_prologue_per_tensor','这里才是这条路径上除以梯度累积步数的位置。'],
          ['engine',2481,2493,'backward','gas_scaled_loss 服务于返回值。沿 loss 继续追踪真正传给反向传播的张量。'],
          ['stage3',1473,1486,'__avg_scatter_grads','排除多节点量化分支后，进入合并的 ReduceScatter。'],
          ['dsreduce',199,208,'reduce_scatter_coalesced','在分片归约前除以通信组大小。改变组或后端后应重新核对。'],
        ],
      },
      fsdp2: {
        title: '累积边界和损失分母分开处理',
        choice: '保留默认梯度平均，前一个微批关闭同步，最后一个微批恢复同步。两个微批在本地相加，默认约去 DP 数 2，因此每个微批使用 Sᵣₘ × 2 / 10。额外再除以累积步数会缩小一半。',
        lines: [
          ['shard',321,343,'set_requires_gradient_sync','对 FSDP 子模块递归切换梯度同步。它不统计标签。'],
          ['group',391,406,'post_backward','关闭同步时保留待累积的未分片梯度，检查额外显存。'],
          ['group',449,469,'foreach_reduce','在同步微批将梯度、通信组和自定义分母交给集合通信。'],
          ['coll',622,640,'_get_gradient_divide_factors','默认分母来自并行组规模。FP32 或 BF16 满足条件时可直接取 AVG，其他分支需核对前后缩放。'],
        ],
      },
    },
  },
  shard: {
    question: '视觉塔加动作头，峰值显存会按卡数均分吗？',
    example: '以 10 亿个可训练参数、8 个 DP 副本为例。若低精度权重和梯度各 2 字节，FP32 主权重与 Adam 两个矩共 12 字节，完整副本需要 16 GB。只切优化器后约 5.5 GB，三类都分片的理想值为 2 GB。',
    formula: 'M = P × (2 / Dw + 2 / Dg + 12 / Do)',
    meaning: 'Dw、Dg、Do 分别是权重、梯度和优化器的分片数。构造预算只计常驻数据。实际需按 dtype、主权重副本、冻结范围、激活与瞬时聚集另算。',
    check: '分开记录初始化、前向、反向、首次 optimizer.step 的峰值和分配来源。将一小层的主权重与两个矩重组，对照单卡更新。',
    lab: ['看 AdamW 与 ZeRO 的状态预算', '../index.html#algorithms'],
    paths: {
      megatron: {
        title: '从连续梯度桶追到本地优化器片段',
        choice: '这里看普通 DistributedOptimizer，关闭 Megatron FSDP。每个 DP rank 负责一段连续范围，更新后恢复模型所需权重。要先按 TP、PP 得到本地层与张量，再计算该范围。',
        lines: [
          ['optim',154,194,'_build_model_gbuf_range','按 DP 组大小切分桶，交叠区间确定每个参数归当前 rank 的部分。'],
          ['optim',2073,2091,'_copy_model_grads_to_main_grads','按参数内相对偏移，从 main_grad 取出本地片段供优化器使用。'],
          ['optim',2270,2291,'step_with_ready_grads','更新后检查参数 AllGather 是立即执行，还是与后续前向重叠。'],
          ['comm',236,254,'start_param_sync','从本地片段还原该桶的计算参数。'],
        ],
      },
      deepspeed: {
        title: '先辨明哪类状态还在复制',
        choice: 'ZeRO-1 切优化器状态，ZeRO-2 再切梯度。完整模型权重仍放不下时再看 ZeRO-3。参数分片能降低常驻量，但当前模块和预取模块的聚集仍可能重叠。',
        lines: [
          ['stage12',422,450,'get_data_parallel_partitions','ZeRO-1/2 共用的初始化路径。模型关联扁平缓冲，当前进程复制所负责的主权重片段。'],
          ['stage3',772,786,'_create_fp16_partitions_with_defragmentation','ZeRO-3 按子组记录每个参数的 ds_tensor 分片。'],
          ['stage3',971,991,'_create_fp32_partitions','检查主权重的设备和精度，识别复用、复制与卸载分支。'],
          ['coord',425,440,'release_sub_module','结束一次使用后，根据后续复用和外部参数状态决定能否释放。'],
        ],
      },
      fsdp2: {
        title: '把模块边界设成通信边界',
        choice: '先对 Transformer 块调用 fully_shard，再处理根模块，最后创建优化器。分组过大，单次完整权重可能占满显存。分组过小，频繁的集合通信增加开销。',
        lines: [
          ['shard',120,130,'fully_shard','每次调用处理尚未被子组接管的参数。自底向上分组是控制峰值与通信粒度的起点。'],
          ['shard',217,233,'FSDPParamGroup','查找本组管理的模块和参数，再构造参数组。'],
          ['fsdpparam',382,389,'_init_sharded_param','把本地片段包装为分布式 DTensor 参数。'],
          ['shard',143,155,'reshard_after_forward','前向后保留完整参数可以省去一次反向前聚集，也会提高驻留量。这里的根模块与子模块默认值有别。'],
        ],
      },
    },
  },
  context: {
    question: '长视频中训练，切了参数还要切序列吗？',
    example: '多视角视频与文字共占 32,768 个位置。以 CP = 4、8 个 K/V 头、每头 128 维、BF16 为例，每张卡的本地序列为 8,192。单层的一份紧凑 K/V 块为 32 MiB。',
    formula: 'K + V = 2 × 8,192 × 8 × 128 × 2 B',
    meaning: '这里只算一条序列的一个块，未乘层数、交换轮次和反向开销。不同路径交换的张量不同。切权重可以减少模型状态，却不会自动缩短输入。',
    check: '固定同一条长样本，关闭随机性。比较完整序列与分块结果中跨边界的 logits、位置编号、掩码和输入梯度，单独覆盖视频与文本交界处。',
    lab: ['调节长窗口与 CP 预算', '../index.html#midtraining'],
    paths: {
      megatron: {
        title: '先看因果切片，再追到注意力后端',
        choice: '标准 GPT 批次路径把序列等分成 2C 份，让开头与末尾的片段配对。这样能均衡因果注意力的工作量。多模态自定义批次需另外处理图像展开、位置与掩码。',
        lines: [
          ['data',856,869,'initialize_model_parallel','为 CP 维创建进程组，定位同一序列的协作 rank。'],
          ['gpt',201,216,'get_batch','TP 批次就绪后，交给上下文并行的本地切片函数。'],
          ['batch',1814,1833,'get_batch_on_this_cp_rank','取 rank r 与 2C − r − 1 两片，掩码的切分维度与普通 token 不同。'],
          ['te',873,897,'TEDotProductAttention','将 CP 组、通信流和实现方式交给 Transformer Engine。具体通信原语取决于后端配置。'],
        ],
      },
      deepspeed: {
        title: '单独检查序列与头的重排',
        choice: '选读 Ulysses 的 DistributedAttention 路径。前向用 All-to-All 交换序列与头的分区，局部注意力计算后再换回。启用 ZeRO-3 本身不会接入这条路径。',
        lines: [
          ['seq',341,355,'DistributedAttention','先确认 sequence_process_group、scatter_idx 与 gather_idx。'],
          ['seq',405,415,'_SeqAllToAll.apply','对查询、键和值分别做布局转换。'],
          ['seq',221,245,'single_all_to_all','检查头数与并行度的可整除性。非均匀头分配另有约束，GQA 要核实 Q 与 KV 的实际分布。'],
          ['seq',428,440,'local_attn','用重排后的 Q、K、V 执行本地注意力，再对输出做反向布局转换。'],
          ['seq',324,328,'_SeqAllToAll.backward','交换输入输出所在维度，将梯度送回原分片。'],
        ],
      },
      fsdp2: {
        title: '模块分片与上下文并行是两套接口',
        choice: 'fully_shard 管理模块参数。序列并行在这个 PyTorch 版本中需要另接实验性 context_parallel。先核对注意力是否走兼容的 SDPA，再验证 CP 维和数据并行维的梯度语义。',
        lines: [
          ['cp',1342,1376,'context_parallel','作用域接收 DeviceMesh 及序列关联缓冲，输入、标签和位置都需要正确指定序列维。'],
          ['cp',1392,1405,'_context_parallel_buffers','按序列切分指定缓冲，离开作用域时恢复需要还原的内容。'],
          ['cp',509,525,'_templated_ring_attention','在环形注意力实现里交换 KV，并按因果关系判断本轮计算。'],
          ['cp',549,562,'sdpa_merger.step','合并每个局部注意力输出和对应的 logsumexp，避免把独立归一化的结果直接平均。'],
        ],
      },
    },
  },
  communication: {
    question: '八张卡中，是谁让取权重的时间露出来了？',
    example: '机器人轨迹混合了双腕与顶视相机。某模块在 9 ms 时需要完整参数，上一阶段直到 7 ms 才发起一段 4 ms 的通信。若能在 5 ms 安排预取，且资源竞争不变，这段等待可被覆盖。',
    formula: '等待 = max(0, 7 + 4 − 9) = 2 ms',
    meaning: '构造一段无额外依赖的时间线。提前发起可能使多个完整模块同时驻留。还要分清前向参数收集和反向梯度归约各自由什么触发。',
    check: '按同一步和通信组对齐各 rank 的输入就绪、提交、完成与消费时间。保持工作量不变，分别比较峰值显存、暴露等待和整步 p95，覆盖视觉分支被跳过的样本。',
    lab: ['对齐四个 rank 的时间线', '../index.html#note/straggler'],
    paths: {
      megatron: {
        title: '追踪最后一个就绪梯度',
        choice: '开启梯度归约重叠时，同桶的参数都就绪才能发起通信。慢分支可能推迟整个桶。先看最后一个参数的就绪时间，再比较不同分桶和 PP 调度下的等待。',
        lines: [
          ['comm',473,490,'register_grad_ready','在最后一个微批追踪就绪集合，凑齐桶组才发起梯度同步。'],
          ['comm',380,406,'start_grad_sync','启用分布式优化器时归约到本地片段，普通分支走 AllReduce。'],
          ['comm',447,471,'finish_grad_sync','检查同步执行、跨流等待或异步句柄等待等分支。'],
          ['optim',2275,2291,'step_with_ready_grads','再沿更新追踪下一轮参数聚集的触发点，避免混淆前后两段通信。'],
        ],
      },
      deepspeed: {
        title: '把参数预取与梯度归约分开看',
        choice: 'ZeRO-3 依赖模块访问顺序与可用空间。预取过多会增加驻留量，过少则计算等待参数。多模态分支可能改变访问顺序，先核实各 rank 的模块选择和集合通信顺序。',
        lines: [
          ['coord',300,318,'fetch_sub_module','枚举当前模块缺失的参数并提交聚集。'],
          ['coord',382,405,'prefetch_bucket_sz','在后续访问队列中预取，受可用参数总量和预取上限共同限制。'],
          ['coord',425,440,'release_sub_module','核对参数仍被哪些子模块引用，判断能否释放。'],
          ['stage3',1387,1409,'__reduce_and_partition_ipg_grads','反向使用独立的归约流和事件队列，按配置进入不同的梯度归约分支。'],
        ],
      },
      fsdp2: {
        title: '让下一层的通信与这一层的计算重叠',
        choice: '先按模块实测等待，再尝试显式预取下一组。更激进的预取可能保留更多内存。序列长度和视觉分支变化时，固定的下一层顺序也需要复查。',
        lines: [
          ['shard',418,436,'set_modules_to_forward_prefetch','显式指定要提前取回的模块。这里可以读到默认和更激进预取的差别。'],
          ['group',344,362,'pre_forward / post_forward','本组计算前等待参数，计算结束后按策略处理分片。'],
          ['coll',202,211,'foreach_all_gather','通信流等待输入拷贝，提交 AllGather 并记录事件。'],
          ['group',384,389,'pre_backward','反向按需取回参数，预取过的组可以直接等待结果。'],
          ['coll',452,468,'foreach_reduce','在归约流上发起 ReduceScatter。把这段时间与参数聚集分别统计。'],
        ],
      },
    },
  },
  checkpoint: {
    question: '恢复训练，下一条轨迹该从哪里开始？',
    example: '数据加载器已预取到样本 112，模型只完成了前 104 条的更新。若保存的是读取端进度，恢复后就会漏掉 105 至 112。假设样本从 1 开始编号，顺序固定且无跳样。',
    formula: '下一条 = 已提交的最后一条 + 1 = 105',
    meaning: '实际的多模态打包和轨迹采样还涉及随机状态、分片清单、未消费的缓冲与动作窗口。仅凭全局步号不能唯一重建采样状态。',
    check: '比较连续运行与中断恢复的下一个批次。逐条核对样本 ID、相机帧位置、掩码、学习率和 Adam 矩。若换并行布局，另测重分片后的数值误差。',
    lab: ['检查预取与消费游标', '../index.html#note/resume'],
    paths: {
      megatron: {
        title: '分片张量和数据迭代器分开跟踪',
        choice: '这里固定 torch_dist 分支。模型和优化器的布局元数据用于分片恢复。数据端能否精确续读还取决于加载器能力和保存路径，尤其是多模态迭代器。',
        lines: [
          ['save',775,815,'generate_state_dict','按配置组装模型、优化器、调度器和随机状态。核对是否跳过某一类。'],
          ['save',714,744,'maybe_save_dataloader_state','检查保存目录和迭代器的 save_state。自定义加载器需显式实现。'],
          ['save',528,535,'dist_checkpointing.save','提交分片状态与保存策略。异步提交还需要确认完成时点。'],
          ['save',979,985,'dist_checkpointing.load','按目标分片状态和加载策略读取。'],
          ['save',1581,1589,'consumed_train_samples','普通续训时恢复已消费样本计数，更新微批数。这里不能替代自定义采样器状态。'],
        ],
      },
      deepspeed: {
        title: '用 client_state 传递训练器状态',
        choice: '所有进程用相同的 tag 调用保存。将数据快照标识、已提交游标等额外状态放进不冲突的业务字段。各 rank 独有的数据加载状态需要另行设计一致的保存与恢复方式。',
        lines: [
          ['engine',3600,3614,'save_checkpoint','读取相同标签、所有进程参与和额外状态的接口约定。'],
          ['engine',3889,3904,'_save_checkpoint','引擎收集调度和全局计数，最后合并 client_state。不要覆盖已有键。'],
          ['engine',3272,3281,'load_checkpoint','检查返回路径和客户状态。ZeRO-3 保存后立即在同个引擎上重载有约束，应重新初始化引擎。'],
          ['engine',3466,3478,'_load_checkpoint','核对哪些键被划入训练器状态，恢复后再重建输入顺序。'],
        ],
      },
      fsdp2: {
        title: '先定义目标布局，再让 DCP 读取',
        choice: '把模块与优化器映射到规范参数名，用 PyTorch Distributed Checkpoint 保存分片。在新布局上创建待加载状态，读取后装回模块和优化器。数据游标与随机状态需要显式纳入保存范围。',
        lines: [
          ['state',1111,1134,'get_state_dict','抽取模型与优化器状态，用规范参数名关联跨布局的分片。'],
          ['write',76,96,'dcp.save','按分片写入。跨版本兼容性需要单独验证。'],
          ['load',53,78,'dcp.load','各 rank 提供一致的键，按目标张量所需的本地分片读取。'],
          ['state',1317,1337,'set_state_dict','用规范名称装回目标对象，遵守 backward 前或 optimizer.step 后的调用边界。'],
        ],
      },
    },
  },
}

const distinguish = {
  loss: '先把每个微批的有效数改成相同，再交换长短样本所在的副本。仅在不等长时失败，回查局部分母。连等长输入也固定相差一个倍数，优先查累积与数据并行的重复缩放。',
  shard: '只降低每卡微批，保留模型、优化器与并行组。若峰值随微批下降，检查激活与重计算。若峰值只在取参时出现，查看预取和释放是否让两组完整权重同时驻留。',
  context: '固定序列总长，让两篇文档的边界在分片前后各移动一个位置。若误差跟着文档走，先查打包隔离。若误差只在固定分片位置出现，查全局位置与远端 K/V 顺序。',
  communication: '对齐同一个桶，分别记录最后一个 rank 就绪和全组完成时刻。如果前者后移、两者间隔却不变，减少桶大小可能无效。先查慢卡的数据与反向依赖。',
  checkpoint: '把恢复后的第一批直接替换成连续运行时留存的输入和噪声。更新重新一致时查采样游标与增强状态。梯度一致而权重不同，再查一阶矩、二阶矩、学习率与计数。',
}

// URLs name a concrete comparison so each panel can be opened and revisited.
const get = id => document.getElementById(id)
const issueLinks = document.querySelectorAll('[data-issue]')
const buttons = document.querySelectorAll('[data-fw]')

function sourceNode([file, first, last, symbol, explanation], framework) {
  const item = document.createElement('li')
  const link = document.createElement('a')
  link.href = 'https://github.com/' + framework.tree + '/' + files[file] + '#L' + first + '-L' + last
  link.target = '_blank'
  link.rel = 'noopener'
  const fn = document.createElement('b')
  fn.textContent = symbol + ' ↗'
  const location = document.createElement('span')
  location.textContent = files[file] + ' · L' + first + '–' + last
  const description = document.createElement('p')
  description.textContent = explanation
  link.append(fn,location)
  item.append(link,description)
  return item
}

function renderSourcePath() {
  const param = new URL(location.href).searchParams.get('framework')
  const key = Object.hasOwn(frameworks, param) ? param : 'megatron'
  const hash = location.hash.slice(1)
  const issue = Object.hasOwn(problems, hash) ? hash :
    document.querySelector('[data-issue][aria-current]')?.dataset.issue || 'loss'
  const problem = problems[issue]
  const framework = frameworks[key]
  const path = problem.paths[key]

  for (const link of issueLinks) {
    if (link.dataset.issue === issue) link.setAttribute('aria-current', 'true')
    else link.removeAttribute('aria-current')
  }
  for (const button of buttons) {
    button.setAttribute('aria-pressed', String(button.dataset.fw === key))
  }
  const question = document.createElement('h3')
  question.textContent = problem.question
  const scenario = document.createElement('p')
  scenario.textContent = problem.example
  const formula = document.createElement('code')
  for (const term of problem.formula.split('　　')) {
    const label = document.createElement('span')
    label.textContent = term
    formula.append(label)
  }
  const notes = document.createElement('p')
  notes.className = 'formula-note'
  notes.textContent = problem.meaning
  get('problem').replaceChildren(question,scenario,formula,notes)
  get('version').textContent = framework.name + ' · ' + framework.tree.split('/').pop().slice(0,7)
  get('decision').textContent = path.title
  get('choice').textContent = path.choice
  get('verify').textContent = problem.check
  get('distinguish').textContent = distinguish[issue]
  get('lab').href = problem.lab[1]
  get('lab').textContent = problem.lab[0] + ' ↗'
  get('symbols').replaceChildren(...path.lines.map(line => sourceNode(line,framework)))
  get('permalink').href = '?framework=' + key + '#' + issue
}

for (const button of buttons) {
  button.addEventListener('click', () => {
    if (button.getAttribute('aria-pressed') === 'true') return
    const url = new URL(location.href)
    url.searchParams.set('framework', button.dataset.fw)
    url.hash = document.querySelector('[data-issue][aria-current]').dataset.issue
    history.pushState(null, '', url)
    renderSourcePath()
  })
}
window.addEventListener('hashchange', renderSourcePath)
window.addEventListener('popstate', renderSourcePath)
renderSourcePath()
