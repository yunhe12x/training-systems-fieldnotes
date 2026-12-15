# 训练框架与 GPU 集群

我负责搭建预训练与中训练基础框架，并参与千卡异构训练平台建设。这里从两条路径拆解一次研究实验。一条跟着作业走，从提交、资源准入到第一个训练步。另一条跟着训练目标走，从损失函数到并行、通信与状态恢复。

**[在线阅读](https://yunhe12x.github.io/training-systems-fieldnotes/)** · [集群架构](https://yunhe12x.github.io/training-systems-fieldnotes/#architecture) · [排障手记](https://yunhe12x.github.io/training-systems-fieldnotes/#notes)

**[全链路工程案例](https://yunhe12x.github.io/training-systems-fieldnotes/systems/index.html)** 记录 NV 同构对照与 NV／PPU 混训的项目结果。项目记录、参考设计与模拟演练分别标注。

- [研究作业与 GPU 调度](docs/systems/cluster.html) · 具身训练的 Volcano 接入、CPU 批任务、多租户与跨机房放置、共享存储排障
- [Kubernetes 源码路径](docs/systems/cluster-sources.html) · v1.34.1 API Server、Job 控制器、调度插件、kubelet 和 CRI
- [节点运行时与训练网络](docs/systems/node-runtime.html) · containerd、Kata、CNI、NUMA 与 RDMA
- [异构训练与 DeepSpeed 优化](docs/systems/fabric.html)
- [全栈版本与算子精度](docs/systems/precision.html)
- [PB 级数据调度与多层存储](docs/systems/data.html)

下载仓库后打开 [docs/index.html](docs/index.html) 即可离线阅读。页面包含两个训练阶段的流程、算法推演、可调整的通信组、系统数据流和排障实验。无需安装依赖或连接 GPU。

![训练框架与集群首页，展示千卡参考拓扑、调度案例与训练系统入口](preview.png)

## 训练排障实验室

[按症状选实验](docs/systems/debugging.html)。案例分别标注已有项目记录、复测方案与独立 CPU 或 GPU 实测。训练站保留四组本地实验，第五组链接到推理专题。

| 现象 | 入口与证据 |
|---|---|
| 共享盘冷启动，GPU 等不到首批 | [eBPF 与调度事件](docs/systems/ebpf.html) · 真实起因，合成的跨 CPU 等待和桶计数，附待 Linux 节点验证的短窗 bpftrace 示例 |
| 切换融合路径后跨行串扰 | [SwiGLU 与壁仞排查路径](docs/systems/fusion.html) · [check_fusion.py](docs/systems/check_fusion.py) 在 CPU 注入行距错误，验证 54 个组合，不能归因于厂商 |
| 相同损失与相反更新 | [JAX 与 PyTorch](docs/systems/parity.html) · 两个框架、六组对照、16 步、动作 VJP 的独立解析检查 |
| 相同轨迹，重跑不一致 | [GPU 确定性审计](docs/systems/determinism.html) · 历史 PPO 实验、池化梯度分解和单机 CPU 对照 |
| 编译后动作偏移 | [美的 VLA 推理](https://yunhe12x.github.io/haokun12x.github.io/systems/inference/vla.html) · 比较同输入和独立滚动，再用 60 组 CUDA 对照检查注意力写入范围 |

使用 `python docs/systems/check_fusion.py` 运行纯 Python 反例。数值对齐实验所用 Python 版本和依赖见 [check_parity.py](docs/systems/check_parity.py) 文件首部。在已安装这些依赖的独立环境中运行 `python docs/systems/check_parity.py`。加上 `--write-js parity-data.js` 可在当前目录重建网页测量文件，先与 `docs/systems/parity-data.js` 比对版本、输入摘要和数值再决定是否替换。页面读取静态数据，离线阅读无需安装 Python。

## 复算放置决策

[placement.rs](docs/systems/placement.rs) 是一份无外部依赖的 Rust 离线示例。使用 6 个虚构节点，先检查租户配额，再枚举可放下两个 Pod 的节点对。抢占示例假设 A02 上有一个优先级更低且可恢复的批次。它只计算候选集合，不连接集群或执行抢占。网站直接回放 [10 个决策快照](docs/systems/placement-data.js)。

在独立的临时目录里复制这份源码，执行以下命令。更新示例时将生成的 JS 与站点中的同名文件对照。

```sh
rustc --edition=2021 --test placement.rs -o verify
./verify
rustc --edition=2021 placement.rs -o placement
./placement --js > placement-data.js
```

## 从哪里开始

- [训练系统 101](docs/systems/training-101.html)　从两个副本的梯度反例切入，沿 [RoboGolf](docs/systems/training-101.html#multimodal) 和 [双臂 USB 插接](docs/systems/training-101.html#embodied) 查看图文目标、领域权重、动作块与未来帧。算例和工程推演均单独标注，KaTeX 随站点提供。
- [源码与选型](docs/systems/sources.html)　用梯度、分片、长序列、通信、恢复五个问题对读 Megatron Core 0.14.0、DeepSpeed 0.18.3、PyTorch 2.8.0 FSDP2。上游链接固定到提交和行号，访问外部代码需要网络。
- [双进程复算](docs/systems/check_update.py)　在有 PyTorch 的环境运行 `python docs/systems/check_update.py`，验证按目标、按副本、按微批及按领域归约。Windows 使用 2.7.1+cpu 的 Gloo 回环设备选项。脚本在 CPU 上验证默认 DDP 的缩放，三套框架的执行顺序另见上面的源码对照。
- [预训练](docs/index.html#pretraining)　改变各副本的有效目标数，比较局部损失均值和全局 token 均值，核对 DDP 的梯度缩放。
- [中训练](docs/index.html#midtraining)　调整窗口与 CP，观察输入预算不变时的注意力工作量、数据副本数与累积微批数。可将配置带入并行分组。
- [算法取舍](docs/index.html#algorithms)　依次推演 AdamW 与 ZeRO、GQA、MoE 和 RoPE。各例使用独立构造数据，展示接口成本、正确性检查与关联章节。
- **拆开 1,024 张卡。** 在「集群架构 → 并行分组」中选中一个 rank，切换 TP、PP、CP、DP 观察通信组。先固定 TP = 8、PP = 4，把 CP 从 1 调到 4，看独立数据副本如何从 32 个变成 8 个。
- **沿数据流查问题。** 切到「系统架构」，从样本组批走到训练引擎和检查点。紫色路径展示回归评测如何影响窗口与语料配比。
- **查找手记。** 用 `Ctrl / ⌘ + K` 检索标题与正文。打开文章后保留地址中的 `#note/…` 即可直达同一篇。

机柜布局、rank 排序和系统接口采用便于推演的参考设计。交互实验里的时间、样本和版本号都是构造数据。文中记录排查方法和设计判断，不披露生产日志、内部地址或未经核实的性能数字。

## 排障索引

| 阶段 | 手记 | 验证方法 |
| --- | --- | --- |
| 预训练 | [集体通信变慢，究竟是谁在等谁？](notes/01-straggler.md) | 切换输入延迟，对齐四个 rank 的时间线 |
| 预训练 | [断点恢复后，为什么同一批样本又出现了？](notes/02-resume.md) | 对照连续运行与中断恢复的样本序列 |
| 预训练 | [显存还剩 15 GB，为什么先 OOM 或触发 NCCL Watchdog？](notes/07-alloc-watchdog.md) | 排查分配器段分裂、`record_stream` 与 Watchdog 雪崩 |
| 中训练 | [窗口拉长后，为什么只有几张卡 OOM？](notes/03-context.md) | 按长度、流水线级与执行阶段拆分显存峰值 |
| 中训练 | [多篇文档打包后，下一篇能看到上一篇吗？](notes/04-packing.md) | 切换因果掩码，观察跨样本注意力 |
| 中训练 | [NV 与 PPU 混训第 400 步突然卡死或发散，先查哪一层？](notes/08-hetero-sync.md) | 按控制面信封、RDMA 可见性与 FP32 归约三层定位 |

## 后训练与推理延伸阅读

后训练独立进入 [Post-Training 101](https://yunhe12x.github.io/post-training-101/?lang=zh#systems)。在后训练页可直接运行 [SFT 标签移位](https://yunhe12x.github.io/post-training-101/?lang=zh#sft-loss)和[策略滞后](https://yunhe12x.github.io/post-training-101/?lang=zh#rollout)实验。旧链接 [策略滞后](docs/index.html#note/rollout)、[SFT 掩码](docs/index.html#note/sft-loss) 与 [后训练索引](docs/index.html#stage/post) 保留，预训练和中训练的列表与搜索仅展示六篇相关手记。另见[推理附录 · 草稿模型和推测解码](docs/systems/speculative.html)。

## 更新手记

用 Node.js 22 或更高版本，在仓库根目录执行以下命令。首次使用先运行 `npm ci`。按照 [写作模板](notes/README.md) 在 `notes/` 新增 Markdown 文件，构建后把源文和生成的 `docs/assets/notes.js` 一起提交。

```sh
npm ci
npm run build
npm test
npm run dev
```

本地预览服务默认监听 [127.0.0.1:4173](http://127.0.0.1:4173/)，可用环境变量 `PORT` 修改。修改 Markdown 后重新运行 `npm run build` 并刷新页面。编辑 CSS 或手写脚本只需刷新页面。

- `npm test` 检查并行组划分、训练预算、算法示例与生成文件的一致性。
- `npm run test:browser` 通过 Playwright 在已安装的 Edge 中验证桌面端、窄屏、搜索、弹窗、实验和直达链接。也可以设置 `BROWSER_CHANNEL=chrome` 使用本机 Chrome。
- 推送至 `main` 后，[GitHub Actions](https://github.com/yunhe12x/training-systems-fieldnotes/actions/workflows/pages.yml) 会重新生成手记、执行测试，并将 `docs/` 发布到 GitHub Pages。将 `SITE_URL` 设为线上首页的完整地址后运行 `npm run test:browser` 即可复测线上站点。

## 文件导航

| 位置 | 内容 |
| --- | --- |
| [docs/index.html](docs/index.html) 与 [site.css](docs/assets/site.css) | 页面布局、导航、阅读器和响应式样式 |
| [cluster.js](docs/assets/cluster.js) 与 [stages.js](docs/assets/stages.js) | Canvas 机柜、光路和两张阶段插图 |
| [workload.js](docs/assets/workload.js) 与 [algorithms.js](docs/assets/algorithms.js) | 训练目标计算、并行配置联动和算法选型推演 |
| [topology.js](docs/assets/topology.js) 与 [system.js](docs/assets/system.js) | 混合并行分组、九个系统模块及数据接口 |
| [app.js](docs/assets/app.js) 与 [labs.js](docs/assets/labs.js) | 阶段讲解、搜索、文章路由和交互实验 |
| [notes/](notes/) 与 [scripts/build.mjs](scripts/build.mjs) | 手记原文与离线内容生成脚本 |
