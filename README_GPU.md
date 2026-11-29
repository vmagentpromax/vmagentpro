# VMAgent H20 / CPU 调度版：修改步骤与详细使用说明

内置场景包括碎片整理、抢占和 GPU/CPU 强度三类，每组约 12 万条正式到达。选机依据、统一时间口径和复跑命令见[场景索引](场景/00_场景索引.md)。

## 1. 本次主要修改了什么

### 第一步：读取真实服务器与任务数据

新增 `vmagent/gpu/environment.py`，提供 `load_nodes()` 和 `load_workload()`：

- 按字段名读取 UTF-8 CSV / JSON，允许 CSV 带 BOM；保留小数 GPU 与 CPU 请求。
- 服务器必须属于同一 `cluster_id`，每个 `server_id` 唯一；任务 `pod_id` 必须唯一。
- 缺字段、重复 ID、负数、非有限数字、非正服务时长直接报错，不静默丢行或补值。
- GPU 型号作为节点资格检查，不把不同型号视作可互换的卡。
- 从任务文件中的 `submit_time_sec` 和 `service_sec` 运行，不在调度环境里再次生成随机到达或缩放时长。

### 第二步：改为整机 CPU + GPU 的资源账本

每个节点单独维护 GPU 总量、CPU 整机核数、剩余 GPU、剩余 CPU。一个任务须在同一台合资格服务器上同时满足两项请求才能运行。

当前每台 H20 为 8 GPU、192 CPU 核，20 台合计 160 GPU、3,840 CPU 核。CPU 不按 NUMA 复制计算；GPU 小数按“等价份额”扣减。显存、RAM、NUMA、ASW 不进入本版约束，也不假设真实设备的 GPU 共享隔离机制已经被模拟。

每次分配和释放都会核对资源守恒。任务结束时只释放它实际分配的资源。

### 第三步：加入时间推进、任务完成与等待队列

新增到达事件和完成事件。任务开始之前只等待，不预占资源；完成时刻按 **实际开始时刻 + service_sec** 计算。提交后因为资源不足而等待的任务，不会在“提交时刻 + 服务时间”被提前释放。

默认使用 `realtime`：一秒模拟时间对应一秒墙钟时间；等待未来事件时程序会按单调时钟等待，调度计算与系统唤醒延迟会体现在开始和完成记录里。它是按时间节奏运行的资源模拟，不会在 H20 上执行真实模型代码。

另有 `fast`：使用同一套到达、分配和释放逻辑，直接推进模拟时间，用于功能检查和批量比较。它不会修改输入文件的时间。

### 第四步：处理暂时等待与永久不可满足

- 暂时没有资源：保留在等待队列，资源释放后重试。
- 型号不存在、请求超过单节点容量、扣除固定背景后永远无法放置：标记 `rejected` 并记录原因，继续处理后续任务。
- 默认队列为 `backfill`：按等待次序查找可放任务，允许后来的小任务越过暂时放不下的任务。
- 可切换 `fcfs`：严格等待队首。永久不可能的任务仍会被拒绝，避免永久堵住队列。
- 同一模拟时刻先处理完成释放，再处理新到达，随后开始放置。
- 达到时间上限或用户停止后，保留尚未到达、等待中、运行中的状态，计入未完成任务。

### 第五步：增加放置策略与策略接口

内置 First Fit、Best Fit 和带种子的 Random。First Fit 取第一个可用节点；Best Fit 在可用节点中选择分配后归一化剩余 GPU 与 CPU 之和最小的节点。

环境每次动作选择一台服务器，20 台节点对应 20 个动作。`observation()` 提供节点剩余资源比例、当前任务的 GPU/CPU 请求、节点型号、可行动作掩码和队列长度，不向策略输入未来真实服务时长或完成时间。

新环境的导入路径就是 `from vmagent.gpu.environment import GpuSchedEnv`（原先还有一个 `schedgym/gpu_env.py` 转调垫片，2026-11-22 随上游半棵树一起移除，见 §8.3）。原有训练网络的 `2N` 个 NUMA 动作、CPU/内存状态形状和 CUDA 依赖与本环境不相同；当前完成了可运行的 GPU 环境、四种队列/放置轴与六个 SpotGPU 开关、数据接口和可视化，旧 DQN/PPO/SAC 模型不能直接加载到新动作空间。

### 第六步：增加网页导入、可视化与结果导出

`vmagent/gpu/dashboard.py` 提供仅本机访问的 HTTP 服务。`vmagent/gpu/static/` 包含网页、样式、刷新与绘图逻辑，不依赖 Node 构建、外部 CDN 或数据库。

上传后的数据保存到本机 `outputs/gpu/dashboard/uploads/`。每次网页实验使用独立目录保存结果；运行中每 0.5 秒刷新一次状态。一次只允许一个网页实验运行。

## 2. 启动前准备

新入口仅使用 Python 标准库，推荐使用已测试的 Python 3.11；最低 Python 3.8。不需要安装原版训练环境的 TensorFlow、Torch、Gym 或 stable-baselines 才能运行本次 GPU 页面。

在 PowerShell 中进入项目根目录：

```powershell
Set-Location -LiteralPath '<仓库根目录>'   # 例如 C:\Users\<你>\Desktop\论文\vmagentpro
python --version
```

如果 `python` 不是你希望使用的解释器，可使用本机已验证的解释器：

```powershell
& '<你的 python.exe 完整路径>' -m vmagent.gpu.dashboard   # 仅当 python 不在 PATH 或不是你要的解释器时
```

以下命令都应从项目根目录运行。

## 3. 最快开始：打开可视化界面

### 3.1 启动服务

**双击 `launcher.bat` 就行**（仓库根目录）。它只做一件事：起本项目的 GPU 调度前端并打开页面。

| 情况 | 行为 |
|---|---|
| 端口 8765 空闲 | 在一个最小化窗口里起服务，等它应答（最多 20 秒），然后打开 `http://127.0.0.1:8765/` |
| 端口 8765 已在监听 | **不重复起服务**，直接开页面 |
| 起不来 | 打印原因并 `pause`，不会静默失败 |

也可以带参数：`launcher.bat dashboard`（与不带参数完全相同，给旧脚本和快捷方式用）。
`打开前端.bat`、`启动器.bat`、`start_dashboard.bat` 曾经只是**一行转调 `launcher.bat` 的壳**，2026-11-23 已删除（桌面上没有快捷方式指向它们，`git checkout HEAD~1 -- <名字>` 随时取回），现在已有的快捷方式继续能用；启动逻辑（解释器选择、端口探测、等待、报错文案）只在 `launcher.bat` 里有一份。

> 以前这个启动器还有一个选项 [2] 去开原版 VMAgent 的 SchedVis 前端。**那条路已经不存在了**：
> 上游那半棵树在 2026-11-22 被移除（§8.3）。要说明的是，SchedVis 本来也**读不到本项目任何一个
> GPU 结果**——它只 `pickle.load` 原版 CPU/MEM 双 NUMA 环境的轨迹，数据模型里没有 GPU、卡型、
> 优先级，也没有"谁被驱逐、谁被搬走"。所以摘掉它没有损失任何能力，只是少了一个误导。

> `.bat` 文件内容必须保持纯 ASCII——cmd.exe 按 ANSI 代码页读取，文件里出现非 ASCII 字节会把解析器打断在半行上。文件名用中文没问题，文件内容不行。**这个文件也不要经由 shell 的 here-doc 重写**：丢弃输出的重定向目标会被改写成"一个不存在的目录"，表现为每次运行都打印一行"系统找不到指定的路径"。

命令行启动也照旧可用：

```powershell
python -m vmagent.gpu.dashboard --port 8765
```

终端出现 `Open http://127.0.0.1:8765` 后，在浏览器打开：

**http://127.0.0.1:8765/**

保持启动服务的终端开启。关闭网页不会停止服务器或正在运行的实验；网页重新打开后可以继续查看当前实验。终端按 `Ctrl+C` 关闭网页服务前，建议先在页面点“停止”，等结果保存完成。

如果 8765 端口已被已有服务使用，可以直接打开已有页面，或另用端口：

```powershell
python -m vmagent.gpu.dashboard --port 8766
```

随后访问 `http://127.0.0.1:8766/`。服务仅监听本机，不需要账号，也不会上传到远程平台。

### 3.2 运行内置场景

1. 从“选择数据”点击一个编号场景。页面默认选中 03_01。
2. 页面按清单载入服务器、任务和开窗背景布局，并填入策略、快速时钟和测量窗口。
3. 点击“开始实验”。运行后下载汇总、任务明细及事件日志。
4. 碎片整理可在 01_02 或 01_03 上分别关闭和开启多步迁移。若要单独测量抢占影响，按场景索引在命令行固定 SpotGPU 配置并切换抢占开关。

编号、各子场景的目的与逐条构造规则见[场景索引](场景/00_场景索引.md)。

## 4. 数据如何上传 / 导入

你可以直接使用内置数据，也可以在页面上传自己的服务器表和任务表。两份文件分别上传，不能把服务器文件放进任务上传框。

### 4.1 上传自定义数据

分别上传 UTF-8 服务器表和任务表，支持 CSV 与 JSON，单文件上限 64 MiB。若任务 JSON 带 `measurement_window_sec`，网页会用该区间填充测量窗。CSV 的测量窗口由表单设置。用于内置实验的开窗背景布局随完整的场景选择加载。带自定义初始布局的输入可以在命令行通过 `--initial-placement` 运行。

### 4.2 自定义服务器 CSV 的必需字段

```csv
server_id,cluster_id,gpu_spec_public,gpu_count,cpu_capacity_cores
server_01,cluster_demo,H20,8,192
server_02,cluster_demo,H20,8,192
```

这是格式示例，不是额外生成的真实服务器。`cpu_capacity_cores` 为整机 CPU 核数。服务器 ID 不可重复，所有服务器须同集群。`asw_id`、快照日期等额外字段可以存在，但不进入调度约束。

JSON 可以使用相同字段的数组，或包在 `{"nodes": [...]}` 中。

### 4.3 自定义任务 CSV 的必需字段

```csv
pod_id,gpu_spec_public,gpu_request,cpu_request_cores,submit_time_sec,service_sec
pod_01,H20,0.19,5,0,68.21436403508773
pod_02,H20,2,8,0.3,12.5
```

这同样只是字段格式示例。实际实验应使用提取的真实 ID 和资源搭配。

- `submit_time_sec`：相对本次实验开始的提交时间，允许为 0，不可为负。
- `service_sec`：实际开始执行后需要的服务时间，必须大于 0。
- `gpu_request`、`cpu_request_cores`：原始资源需求，保留小数，不取整。
- `gpu_spec_public`：例如 H20。JSON 也可用 `allowed_gpu_types: ["H20"]`。
- `pod_id`：每个任务唯一，不把同一 Pod 的跨小时重复观测作为新任务。
- `cluster_id` 如存在，必须与所选节点集群一致；任务的原始 `server_id` 作为来源记录，不绑定新实验的目标节点。
- 其余来源和时长歧义字段可以保留，运行结果会保留 `duration_match_status`。

上传前应为每条任务准备 `submit_time_sec` 和 `service_sec`。内置任务的时长来源逐行记在 `duration_match_status` 中。

## 5. 可视化界面怎么看

### 5.1 顶部进度

- “已完成 / 总任务”：完成数量和全部输入数量。
- “运行中”：已分配资源、尚未完成的任务。
- “等待中”：已经到达但尚未分配资源的任务。
- “永久不可满足”：型号不匹配或在空节点上也永远放不下的请求。
- “模拟时间 / 墙钟时间”：前者是实验内部时钟；后者是本次运行真实消耗的时间，结束后停止增长。

达到时间上限或点击停止，不意味着所有任务完成。查看结束原因、未完成数量和任务状态，不能只看页面“实验结束”。

### 5.2 两张曲线

“节点池资源预留率”显示已分配 GPU 和 CPU 的数量占节点池总容量的比例；CPU 包含显式设置的固定背景。曲线不是 GPU SM 利用率，也不是 CPU 实际执行利用率。

“等待队列长度”显示已到达且待调度的 Pod 数；任务到达后立即安排时也可能产生很短的队列尖峰。

页面另列“提供负载”和“资源预留率”：提供负载按输入的理想到达/运行区间积分；实际预留按真实分配与释放事件积分。运行中预留率按已观测的窗口部分显示，正常排空后按完整测量窗口显示；被用户停止或时间上限截断的结果按已覆盖时段统计，不把未观测部分当成空闲。不同分母不要直接比较。

### 5.3 服务器资源与任务明细

服务器表列出各节点剩余 GPU、剩余 CPU 和固定背景 CPU。正常排空后应恢复到原始容量（若设置背景，CPU 可用量仍扣除背景）。

任务明细可按状态筛选，查看到达、服务、开始、结束和等待时间。`finish_time_sec` 是实际完成记录，排队期间为空；“多段：最长段代理”保留原始时长匹配的不确定性。悬停“永久不可满足”状态可查看拒绝原因。

最近事件列表按时间倒序，帮助检查任务是否按时到达、是否等待过资源、完成后是否释放。

## 6. 下载结果与本地目录

实验结束或停止后，左侧出现下载链接：

- “运行汇总” → `summary.json`：计数、时间、等待、提供负载、资源预留率等。
- “任务明细” → `tasks.csv`：每个 Pod 的最终状态、分配节点、提交/开始/完成时间、等待及拒绝原因。
- “资源曲线” → `resource_history.csv`：完整事件时间线上的资源与队列数据。
- “事件日志” → `events.csv`：到达、开始、完成、拒绝及结束事件。
- “最终节点状态” → `nodes_final.csv`：核对资源释放。
- “输入与配置” → `run_manifest.json`：本次输入文件位置、策略、参数及任务元数据。

网页实验分别保存到：

```text
<仓库根目录>\outputs\gpu\dashboard\runs\<run_id>\
```

网页会显示当前结果的绝对目录。文件在关闭页面或服务后仍保留。`outputs/gpu/` 已加入 `.gitignore`，上传和运行结果不会默认进入 Git 变更。

## 7. 命令行运行

```powershell
python -m vmagent.gpu.run --scene 03_01
python -m vmagent.gpu.run --scene 01_02 --migration none --output outputs/gpu/01_02_no_migration
python -m vmagent.gpu.run --scene 02_01 --policy first_fit --output outputs/gpu/02_01_first_fit
python -m vmagent.gpu.run --help
```

`--scene` 读取场景清单，共用网页预设。自定义数据使用 `--nodes` 和 `--tasks`，可加 `--initial-placement`。自定义输入建议明确指定测量窗口和模拟上限。重复使用同一 `--output` 会覆盖同名结果文件。比较策略时应固定输入、种子、背景与测量窗。

## 8. 程序中接入自己的策略

```python
from vmagent.gpu.run import make_environment
from vmagent.gpu.environment import DEFAULT_NODES, DEFAULT_TASKS

env, metadata = make_environment(DEFAULT_NODES, DEFAULT_TASKS, clock="fast")
observation = env.reset()
while not env.done:
    # 在这里调用自己的策略；只选择 avail=1 的服务器索引。
    action = next(i for i, available in enumerate(observation["avail"]) if available)
    observation, reward, done, info = env.step(action)
env.export("outputs/gpu/my-policy")
```

观察中的 `obs` 是 N×2 的 `[剩余GPU/总GPU, 剩余CPU/总CPU]`；`feat` 是 `[GPU请求, CPU请求]`；`avail` 是 N 个节点的动作掩码。环境自行等待并推进到下一个可放置决策，策略不需要输出虚假的“拒绝”动作来跳过暂时缺资源的任务。`reward` 当前是每次成功开始任务 +1，尚未设计等待时间等 RL 奖励。

旧 `vmagent/train.py` 的网络维度和经验回放依赖旧状态接口；该文件与整个 RL 训练侧已在 2026-11-22 移出工作树（§8.3）。若后续接入 DQN/PPO/SAC，需要重新适配网络输入、N 个动作、掩码、终止转移和奖励并重新训练，不能用原 NUMA 模型权重直接评估 H20 场景——需要参考时按 §8.3 的命令从 git 历史里取回。

## 8.3 与上游 VMAgent 的关系：那半棵树去哪了（2026-11-22）

本仓库脱胎于 https://github.com/mail-ecnu/VMAgent （基线提交 `1ffabd6`）。在删之前，我们对上游已发布代码的**实质改动只有 17 行**（`.gitignore` +12、`README.md` +5），其余全是新增。

现在**上游那半棵树已从工作树移除**，因为它是 CPU/内存 + NUMA 的强化学习那套，与本项目要做的事情（阿里 ASI trace 上的 GPU/CPU 时序资源调度仿真）已经不相交，留着只会让人以为这里有两套可用的系统。移除的内容：

| 路径 | 原来是什么 |
|---|---|
| `schedvis/` | 上游自带的 Dash 前端（CPU/MEM 双 NUMA 视图，1,701 行）。只能吃它自己那个环境的 pickle 轨迹，**一个 GPU 结果都画不出来** |
| `schedgym/`、`vmagent/schedgym/` | 上游的 CPU/NUMA  gym 环境（无时钟、无等待队列、放不下就结束 episode，`reward()` 恒为 1）；含我们加的 4 行导入垫片 `schedgym/gpu_env.py` |
| `vmagent/{learners,modules,components,controllers,config,data,utils}`、`vmagent/{train,test,baselines}.py` | 强化学习训练侧（DQN/PPO/SAC/Qmix、回放、控制器）与上游自带的华为数据集 |
| `docs/source/`、`docs/{Makefile,make.bat,requirements.docs.txt}` | 上游 sphinx 文档（讲的就是上面那些） |
| `conda_env.yml`、`require_sched.txt`、`setup.py` | 上游训练环境依赖清单（`numpy==1.16.5`、`gym==0.10.9` 等）与打包脚本 |

**没有删的**：`LICENSE`、`.gitignore`、`场景/05_场景构建与选型/server_selection/`（我们自己的场景构建脚本与数据）；`README.md` 改成本仓库的首页说明。

**这只是一次普通提交，不是历史重写**——111 个文件全在 git 里，随时取回：

```bash
git show 1ffabd6:schedvis/dashboard/callbacks.py      # 看某个文件原文
git checkout 1ffabd6 -- schedvis/ vmagent/config/     # 整目录取回工作树
```

删之前把里面**值得抄的设计**逐条抄成了一份清单（含每个文件的路径与行号、搬过来对应哪个待办编号）：
`vmagentpro调研与改进方案/02_外部调研/原版VMAgent可借鉴点_删除前逐条抄下的清单.md`。
其中最有价值的三条：SchedVis 的"两条轨迹共用一根时间轴的 A/B 对比回放"（→ M34）、
它的"整集群剩余资源矩阵 + 可拖动回放"（→ M33）、以及 `vmagent/config` 那套
`default.yaml → envs/<场景>.yaml → algs/<策略>.yaml` 三层深合并的配置（→ M18，
我们目前 ~25 个命令行参数正需要它）。

## 8.1 SpotGPU 的六个开关

`spotgpu` 不再是一个写死的策略，而是六个正交开关的一组取值（定义与出处都在 `vmagent/gpu/spotgpu.py`）。**默认值等于本仓库历史上那个 `spotgpu`**，所以不写任何开关时结果与以前逐位相同。

| 开关 | 取值 | 默认 | 含义与依据 |
|---|---|---|---|
| `preemption` | 开 / 关 | 开 | HP 是否可以驱逐 LP。关掉就是"只用 SpotGPU 的放置排名、不抢占" |
| `victim_selection` | `cost` / `random` | `cost` | 受害者按论文 §4.2 的损失成本 `C_t=G_t·(now−τ_ck)` 选，还是随机选。随机是论文自己用的对照 |
| `victim_prefix` | `joint` / `gpu` | `joint` | 驱逐前缀的停止条件。`joint` 要求 GPU 与 CPU 都补足（本引擎历史行为）；`gpu` 是论文字面的 `Σ G_t ≥ G_hp`，只看 GPU 就停 |
| `hp_first_queue` | 开 / 关 | 关 | 是否先扫各需求组的 HP 队首再走普通 backfill。论文没给全局队列规则，这是本地实验规则 |
| `placement_terms` | `packing` / `co_locate` / `history` 的前缀 | 三者全开 | 论文 §4.2.1 的三项排序，按顺序只破上一项的平局。去掉尾部就是论文的消融基线 |
| `placement_cpu_aware` | `none` / `sum` / `lexicographic` | `none` | 打包项要不要看 CPU。`none` 是论文（只看空闲 GPU）；`sum` 与本引擎 `best_fit` 同形（归一化求和）；`lexicographic` 与碎片整理 benchmark 同形（GPU 优先、CPU 只破平） |

命令行用法：

```bash
python -m vmagent.gpu.run --policy spotgpu --spotgpu-variant paper_cost ... ^
  --spotgpu-victim-prefix gpu --spotgpu-cpu-aware sum
```

`--spotgpu-variant` 先装入一组预设开关（`legacy_spotgpu` / `paper_cost` / `no_preempt` /
`random_victim` / `paper_baseline` / `no_history`），后面的显式 `--spotgpu-*` 再逐项覆盖。
这六个预设就是 `experiments/preemption_20261107/harness.py` 里那五个实验策略加原
`spotgpu`；`tools/verify_spotgpu_variants.py` 逐字段核对过"开关组合 == 原来那份子类实现"。

**为什么把论文字面读法做成非默认。** 论文的 `Σ G_t ≥ G_hp` 只提 GPU，但本引擎是建模 CPU 的：
如果照字面只看 GPU 就停止驱逐，可能落到一个 CPU 根本放不下的节点。所以 `gpu` 选项**不会**允许超订，
它改变的是"驱逐几个、代价多少"——`gpu` 驱逐更少然后可能放弃该节点，`joint` 继续驱逐直到 CPU 也够、
付出更高代价但成功。在 CPU 已经 100% 预留、H20 池还有 38% GPU 空着的场景 F 上，这个区别不小，
实测数字见 `tools/measure_spotgpu_cpu_axes.py` 的输出。

## 8.2 迁移（碎片整理）开关

`--migration {none,one_move,cheap_multi,first_multi}` 默认 `none`。四个语义开关
`--reserve-destination` / `--release-source-when` / `--no-pause-service` / `--no-block-admission`
的默认值等于合作者 benchmark 引擎的现行为，逐格核对见 `场景/03_碎片整理与十场景/benchmark_s1s4_20261122/README.md`。

## 9. 场景验证

```powershell
python -m unittest discover -s tests -q
python tools/verify_metric_formulas.py
```

测试覆盖场景输入校验、相同服务器与小时配额、碎片迁移和 HP/LP 抢占。旧基准与复现入口见[场景索引](场景/00_场景索引.md)。

## 10. 常见问题

**提示 No module named vmagent：**先进入**仓库根目录**再执行 `python -m ...`，不要进入 `vmagent` 子目录运行新入口。

**网页打不开：**确认启动终端仍在运行、端口与地址一致；默认网址是 `http://127.0.0.1:8765/`。第一次用快速模式检查也可以。若在受限执行环境中无法访问监听端口，直接在普通本机 PowerShell 启动上述服务，不需要修改防火墙或关闭安全设置。

**Duplicate pod_id / server_id：**输入含重复身份，请先在数据准备阶段去重和核对资源变化；环境不会把重复观测自动当作新任务。

**Missing / must be finite / service_sec 报错：**检查字段名、UTF-8 编码、空值、负数、NaN，以及是否误选了尚未配时间的需求表。

**某个任务被拒绝：**看任务明细的 `rejection_reason`。每个任务须能放在一台服务器上，不能仅因 20 台合计容量足够，就认为 16 GPU 的单个任务能放进某台 8 GPU 节点。本版不实现跨节点 gang placement。

**B～E 还不能直接运行：**它们目前只有真实需求字段；需要按真实执行段配好 `service_sec`、明确生成 `submit_time_sec` 后再上传。

**为什么 fast 和 realtime 时间略有差异：**fast 使用精确事件时刻；realtime 包含线程唤醒、调度计算和操作系统计时粒度。这批输入中有亚毫秒服务时间，真实时间模式不能保证亚毫秒精确执行；程序保留原值，不擅自拉长短任务。

**终止后任务还在 running / waiting：**表示实验被停止或达到上限，不是假装任务已完成；查看 `unfinished` 和 `end_reason`。正常 `drained` 排空应为 0。

**修改网页后没更新：**刷新网页；如果修改了 Python 后端，先停止实验，再在启动终端按 Ctrl+C 后重启服务。

## 11. 代码位置

```text
vmagent/gpu/contract.py       输入契约：CSV/JSON 字段、数值校验、节点与工作负载装载、初始布局
vmagent/gpu/ledger.py         整机 GPU+CPU 账本：能不能放、放、释放、越界检查、拒绝原因
vmagent/gpu/queues.py         等待队列：FCFS/回填、按需求分组的游标扫描、CPU 段树、阻塞归因
vmagent/gpu/clock.py          时间推进：事件堆、fast/realtime 两种时钟、同刻先释放后准入
vmagent/gpu/placement.py      放置策略：first/best/worst/random，以及 SpotGPU 的三项排序
vmagent/gpu/preemption.py     SpotGPU 受害者代价、前缀判定、驱逐与抢占决策
vmagent/gpu/migration.py      响应式碎片整理：撤离计划、迁移执行、四个预留语义开关
vmagent/gpu/metrics.py        指标层：时间积分、事件流重建（run_segments / integrate_events）、
                              两种 p95 定义、summary
vmagent/gpu/spotgpu.py        SpotGPU 六个开关的登记表与默认值
vmagent/gpu/environment.py    编排层：把上面几块拼成 GpuSchedEnv，并对外保留旧导入名
vmagent/gpu/run.py            命令行实验入口
vmagent/gpu/matrix.py         多进程策略矩阵（放置 × 队列 × 优先级开关并行）
vmagent/gpu/compare.py        两次运行的容差对比（屏蔽跨解释器末位 ULP 噪声）
vmagent/gpu/dashboard.py      本地上传、内置数据集、后台运行、状态与下载接口
vmagent/gpu/static/           可视化网页
launcher.bat                  GPU 前端启动器（唯一实现；另外 3 个 .bat 各是一行转调）
tools/ab_engine_diff.py       新旧引擎等价性核对：summary + 全部 records + 全部 events 精确比对
tools/verify_golden_runs.py   按归档 manifest 重跑 14 组场景 F golden 并逐字段对比
tools/verify_spotgpu_variants.py 六开关实现 vs 原子类实现，逐字段核对六个变体
tools/audit_metric_derivations.py 四处"预留 GPU·秒"算法互相对比（M1 收敛的依据）
tools/trace_fidelity_probe.py     上游 ASI v2026 trace 的延迟与利用率实测
tools/extract_scene_truth_from_trace.py 把某个场景用过的机器在 trace 里的观测行取回来
tools/calibrate_replay_delay.py     仿真排队延迟 vs trace 实测调度延迟
tools/measure_workload_footprint.py 每任务保留字节、整局墙钟与工作集实测（规模数字的来源）
tools/check_doc_line_references.py  文档里每条 文件.py:行号 引用是否还落在文件内
tools/check_referenced_paths.py  文档与代码里写下来的场景路径是否还存在（搬迁后 420 条 0 悬空）
tests/test_gpu_environment.py 关键行为验证
tests/test_gpu_dashboard.py   上传、内置数据、运行、停止与下载验证
tests/test_gpu_matrix.py      并行矩阵与串行结果逐字段一致性
tests/test_spotgpu_demo_scene.py 抢占演示场景的行为契约
tests/test_request_scenes.py  场景构建与指标口径（需要 numpy/pandas，缺了就跳过）
experiments/spotgpu_demo/     演示场景构建脚本
场景/00_场景索引.md             场景编号、统一输入、来源和复跑方法
README_GPU.md                本文：修改步骤与详细使用说明
```
