# 千卡训练手记 · Cluster Notes

**[在线阅读](https://yunhe12x.github.io/training-systems-fieldnotes/)** · [集群架构](https://yunhe12x.github.io/training-systems-fieldnotes/#architecture) · [排障手记](https://yunhe12x.github.io/training-systems-fieldnotes/#notes)

**[全链路工程案例](https://yunhe12x.github.io/training-systems-fieldnotes/systems/index.html)** 记录 NV 同构对照与 NV／PPU 混训的项目结果，并把训练平台拆成可以逐步查看的工作流。四个专题包含参考架构、验收方法和模拟演练。

- [异构训练与 DeepSpeed 优化](docs/systems/fabric.html)
- [全栈版本与算子精度](docs/systems/precision.html)
- [PB 级数据调度与多层存储](docs/systems/data.html)
- [草稿模型和推测解码](docs/systems/speculative.html)

我把搭建训练系统时反复遇到的问题整理成这本手记。一个训练步慢了，怎么找到最晚到达同步点的那张卡？长文档开始混入后，为什么某个流水线级先耗尽显存？在线采样的回答，究竟来自哪一版策略？

下载仓库后打开 [docs/index.html](docs/index.html) 即可离线阅读。页面包含三段训练流程、可调整的通信组、系统数据流和排障实验。无需安装依赖或连接 GPU。

![千卡训练手记首页，展示机柜拓扑、两项项目结果和四个技术专题入口](preview.png)

## 从哪里开始

- **看一次训练怎么跑。** 在「训练阶段」中选择预训练、中训练或后训练，逐步查看每个环节的输入、处理方式和工程取舍。
- **拆开 1,024 张卡。** 在「集群架构 → 并行分组」中选中一个 rank，切换 TP、PP、CP、DP 观察通信组。先固定 TP = 8、PP = 4，把 CP 从 1 调到 4，看独立数据副本如何从 32 个变成 8 个。
- **沿数据流查问题。** 切到「系统架构」，从样本组批走到训练引擎和检查点。沿紫色路径可以追踪在线强化学习如何把新策略生成的轨迹交回训练端。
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
| 后训练 | [采样吞吐提高了，策略为什么越来越旧？](notes/05-rollout.md) | 改变版本差阈值，检查被过滤的轨迹 |
| 后训练 | [SFT 损失下降，模型却在复述问题](notes/06-sft-loss.md) | 对齐目标 token、标签与移位后的损失 |

## 更新手记

用 Node.js 22 或更高版本，在仓库根目录执行以下命令。首次使用先运行 `npm ci`。按照 [写作模板](notes/README.md) 在 `notes/` 新增 Markdown 文件，构建后把源文和生成的 `docs/assets/notes.js` 一起提交。

```sh
npm ci
npm run build
npm test
npm run dev
```

本地预览服务默认监听 [127.0.0.1:4173](http://127.0.0.1:4173/)，可用环境变量 `PORT` 修改。修改 Markdown 后重新运行 `npm run build` 并刷新页面。编辑 CSS 或手写脚本只需刷新页面。

- `npm test` 检查并行组划分、默认映射与生成文件的一致性。
- `npm run test:browser` 通过 Playwright 在已安装的 Edge 中验证桌面端、窄屏、搜索、弹窗、实验和直达链接。也可以设置 `BROWSER_CHANNEL=chrome` 使用本机 Chrome。
- 推送至 `main` 后，[GitHub Actions](https://github.com/yunhe12x/training-systems-fieldnotes/actions/workflows/pages.yml) 会重新生成手记、执行测试，并将 `docs/` 发布到 GitHub Pages。将 `SITE_URL` 设为线上首页的完整地址后运行 `npm run test:browser` 即可复测线上站点。

## 文件导航

| 位置 | 内容 |
| --- | --- |
| [docs/index.html](docs/index.html) 与 [site.css](docs/assets/site.css) | 页面布局、导航、阅读器和响应式样式 |
| [cluster.js](docs/assets/cluster.js) 与 [stages.js](docs/assets/stages.js) | Canvas 机柜、光路和三张阶段插图 |
| [topology.js](docs/assets/topology.js) 与 [system.js](docs/assets/system.js) | 混合并行分组、九个系统模块及数据接口 |
| [app.js](docs/assets/app.js) 与 [labs.js](docs/assets/labs.js) | 阶段讲解、搜索、文章路由和交互实验 |
| [notes/](notes/) 与 [scripts/build.mjs](scripts/build.mjs) | 手记原文与离线内容生成脚本 |
