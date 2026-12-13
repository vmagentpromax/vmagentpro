# VMAgentPro GPU 引擎参考手册

内置场景包括碎片整理、抢占和 GPU/CPU 强度三类，每组约 12 万条正式到达。选机依据、统一时间口径和复跑命令见[场景索引](scenarios/00_INDEX.md)。
## 1. 本文范围

GPU 引擎参考手册：SpotGPU 六开关全表、迁移开关、输入字段、网页界面、接入自己的策略、代码位置。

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
启动逻辑（解释器选择、端口探测、等待、报错文案）只在 `launcher.bat` 里有一份。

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

编号、各子场景的目的与逐条构造规则见[场景索引](scenarios/00_INDEX.md)。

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

## 8.3 上游与许可

本仓库基于 [mail-ecnu/VMAgent](https://github.com/mail-ecnu/VMAgent)（基线提交 `1ffabd6`），
新增独立的 GPU/CPU 时序调度引擎。上游的 CPU/NUMA 强化学习侧代码保留在 git 历史中，不在当前工作树。
许可见 `LICENSE`。


## 8.1 SpotGPU 主策略与消融实验

`--policy spotgpu` 运行主策略。普通放置依次使用 GPU 打包、同类共置和驱逐历史。HP GPU 任务需要抢占时，按检查点损失选择 LP GPU 任务，并要求目标节点的 GPU 与 CPU 都能满足请求。

**HP GPU 优先尝试默认关闭**，先按所选普通队列规则调度。可在网页选择 SpotGPU 后开启“HP GPU 优先尝试”，或用 `--spotgpu-hp-first-queue`。开启后先尝试各需求组的 HP GPU 队首，直接放不下时再考虑抢占。比较消融时，各组应使用相同的队列设置。

| `--spotgpu-ablation` | 相对于主策略的改动 |
|---|---|
| `no_preempt` | 关闭抢占 |
| `random_victim` | 改为随机选受害者 |
| `no_history` | 从普通放置排序中去掉驱逐历史 |
| `paper_baseline` | 组合对照，随机选受害者，普通放置只做 GPU 打包 |

```powershell
python -m vmagent.gpu.run --scene 02_04 --policy spotgpu
python -m vmagent.gpu.run --scene 02_04 --policy spotgpu --spotgpu-hp-first-queue --output outputs/gpu/02_04_hp_first
python -m vmagent.gpu.run --scene 02_04 --policy spotgpu --spotgpu-ablation random_victim --output outputs/gpu/02_04_random_victim
```

`--spotgpu-variant` 仍接受归档命令中的旧预设。旧预设 `hp_first`、`paper_cost` 及旧消融名自带 HP 优先，`legacy_spotgpu` 使用主策略默认配置。新实验使用 `--spotgpu-ablation`，并通过独立开关选择队列规则。显式参数可覆盖预设值。

高级配置字段和默认值定义在 `vmagent/gpu/spotgpu.py`。

| 开关 | 取值 | 默认 | 含义与依据 |
|---|---|---|---|
| `preemption` | 开 / 关 | 开 | HP 是否可以驱逐 LP。关掉就是"只用 SpotGPU 的放置排名、不抢占" |
| `victim_selection` | `cost` / `random` | `cost` | 受害者按论文 §4.2 的损失成本 `C_t=G_t·(now−τ_ck)` 选，还是随机选。随机是论文自己用的对照 |
| `victim_prefix` | `joint` / `gpu` | `joint` | 驱逐前缀的停止条件。`joint` 要求 GPU 与 CPU 都补足（本引擎历史行为）；`gpu` 是论文字面的 `Σ G_t ≥ G_hp`，只看 GPU 就停 |
| `hp_first_queue` | 开 / 关 | 关 | 是否先扫各需求组的 HP GPU 队首再走普通队列。这是本仓库的队列选项 |
| `placement_terms` | `packing` / `co_locate` / `history` 的前缀 | 三者全开 | 论文 §4.2.1 的三项排序，按顺序只破上一项的平局。去掉尾部就是论文的消融基线 |
| `placement_cpu_aware` | `none` / `sum` / `lexicographic` | `none` | 打包项要不要看 CPU。`none` 是论文（只看空闲 GPU）；`sum` 与本引擎 `best_fit` 同形（归一化求和）；`lexicographic` 与碎片整理 benchmark 同形（GPU 优先、CPU 只破平） |

**为什么把论文字面读法做成非默认。** 论文的 `Σ G_t ≥ G_hp` 只提 GPU，但本引擎是建模 CPU 的：
如果照字面只看 GPU 就停止驱逐，可能落到一个 CPU 根本放不下的节点。所以 `gpu` 选项**不会**允许超订，
它改变的是"驱逐几个、代价多少"——`gpu` 驱逐更少然后可能放弃该节点，`joint` 继续驱逐直到 CPU 也够、
付出更高代价但成功。在 CPU 已经 100% 预留、H20 池还有 38% GPU 空着的场景 F 上，这个区别不小，
实测数字见 `tools/measure_spotgpu_cpu_axes.py` 的输出。

### 评价指标

主表三列，定义在 `GpuSchedEnv.main_metrics()`，由 `tools/evaluate_scenarios.py` 排在每行最前：

| 列 | 回答的问题 |
|---|---|
| HP GPU 300 秒启动率 | 抢占让更多高优 GPU 任务及时开跑了吗 |
| LP GPU 平均周转时间 | 低优 GPU 任务从提交到最终完成多付了多少时间 |
| 窗口内抢占损失（GPU·小时） | 被打断的任务丢掉了多少检查点之后的工作 |

三列都按测量窗算，而不是按整局。启动率的分母只包含观察期完整的样本，运行被提前截断时以停止时刻而不是窗尾判定；LP 周转时间是**已完成样本的均值**，必须和同行的窗末完成率一起读；抢占损失由事件日志逐次重建，开窗背景在窗内丢掉的进度也计入。首响 P95、驱逐次数、受害任务数、重复驱逐、预留率和峰值都退到诊断列。完整口径与依据见[场景索引](scenarios/00_INDEX.md)的评测口径一节。

`main_metrics()` 不在 `summary()` 里：`snapshot()` 在运行中反复调用 `summary()`，而这三列要扫整条事件流；分开还让归档的 `summary.json` 逐字段对比继续有效。

## 8.2 迁移（碎片整理）开关

`--migration {none,one_move,cheap_multi,first_multi}` 默认 `none`。四个语义开关
`--reserve-destination` / `--release-source-when` / `--no-pause-service` / `--no-block-admission`
的默认值等于合作者 benchmark 引擎的现行为，逐格核对见 `场景/03_碎片整理与十场景/benchmark_s1s4_20261122/README.md`。

## 9. 场景验证

```powershell
python -m unittest discover -s tests -q
python tools/verify_metric_formulas.py
```

测试覆盖场景输入校验、相同服务器与小时配额、碎片迁移和 HP/LP 抢占。旧基准与复现入口见[场景索引](scenarios/00_INDEX.md)。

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
tools/verify_spotgpu_variants.py 逐字段核对历史 SpotGPU 预设与实验实现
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
scenarios/00_INDEX.md             场景编号、统一输入、来源和复跑方法
README_GPU.md                本文：修改步骤与详细使用说明
```
