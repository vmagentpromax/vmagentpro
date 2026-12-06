# VMAgent GPU/CPU 调度版（中文说明）

本仓库是 [mail-ecnu/VMAgent](https://github.com/mail-ecnu/VMAgent) 的一个改造分支，仓库地址：

- https://github.com/vmagentpromax/vmagentpro
- 初始版本基于 commit：`cb828fdd153afae208558d006acbc59ddb2e64c5`；后续中文文档与前端改版在 `main` 分支。

它保留原版 VMAgent 的代码结构，同时新增了一套面向 **H20 GPU + CPU** 的定时资源调度环境。与只做 CPU/内存/NUMA 的原始模拟器不同，这套环境按任务真实的 `submit_time_sec` 到达，按 `service_sec` 完成，并在同一台服务器上同时检查 GPU 与 CPU 余量。

> 一句话：这是“给定一个节点池和一份带到达/执行时间的任务序列，按 First Fit / Best Fit / SpotGPU 等策略做 GPU+CPU 联合放置”的可运行模拟器，不是 GPU 性能模拟器，也不会在 H20 上执行真实模型。当前内置 13 个子场景，节点池从 19 台 H20 到 100 台 H20 不等，见[场景索引](scenarios/00_INDEX.md)。

相关文档（三份 README 分工，不重复）：

- [README.md](README.md)：仓库首页，30 秒跑起来 + 策略分类 + 核对命令
- [README_CN.md](README_CN.md)：本文件，中文使用指南（目录、输入格式、调度模型、输出、限制）
- [README_GPU.md](README_GPU.md)：GPU 引擎**参考手册**（SpotGPU 六开关全表、迁移开关、网页界面、接入自己的策略、代码位置）
- [场景索引](scenarios/00_INDEX.md)：当前 12 场景、原始数据来源与重建方式
- `../vmagentpro调研与改进方案/01_现状梳理/`：系统级架构与契约、策略全集与指标口径的**权威描述**
- `../vmagentpro准备工作/仓库结构与调度策略说明.md`：仓库结构 + 策略清单 + 每策略评价指标（2026-12-06）

---

## 一、这套环境做了什么

新增的 GPU 环境位于 `vmagent/gpu/`，主要能力：

1. **读取真实节点和任务**：节点 CSV、任务 CSV/JSON；保留小数 GPU 请求与 CPU 核数。
2. **整机资源账本**：每台节点同时维护 GPU 总量/剩余量和 CPU 总量/剩余量；一个任务必须在同一台节点上同时满足两项请求。
3. **时间推进**：处理到达事件、开始放置、完成释放；任务等待期间不预占资源；完成时刻 = 实际开始时刻 + `service_sec`。
4. **等待与拒绝**：暂时放不下的任务进入等待队列；型号不匹配、单节点容量绝对放不下的任务标记 `rejected` 并记录原因。
5. **放置策略**：`first_fit`、`best_fit`、`worst_fit`、`random`；队列策略 `backfill` 或 `fcfs`。
6. **两种时钟**：`fast` 直接推进模拟时间，适合功能检查和批量实验；`realtime` 按墙钟节奏推进，适合观察真实到达过程，可用 `--speed` 加速。
7. **网页入口**：本机 HTTP 服务，支持上传节点/任务文件、运行、查看状态、下载结果。
8. **统计输出**：提供负载、实际资源预留率、等待时间、队列长度、峰值资源、任务明细等。

### 与原版 VMAgent 的边界

- 原版的 NUMA、CPU 配额、内存、虚拟机生命周期和 RL 训练网络仍然是原代码；新 GPU 环境是独立入口。
- 新环境**不建模** GPU 显存、主机 RAM、NUMA、ASW 拓扑和跨节点 gang placement。
- 新环境是“资源请求账本”，不是 GPU SM 利用率或真实执行性能的模拟。
- 原版的 DQN/PPO/SAC 模型输入维度（2N 个 NUMA 动作）与新环境的 N 个服务器动作不兼容，不能直接加载旧权重；需要重新适配和训练。

---

## 二、目录结构

```text
vmagentpro/
├─ README.md                 仓库首页（30 秒跑起来 + 策略分类 + 核对命令）
├─ README_CN.md              本文件：中文使用指南
├─ README_GPU.md             GPU 引擎参考手册（开关全表、网页、接入自己的策略、代码位置）
├─ launcher.bat              唯一启动器（起网页并打开 http://127.0.0.1:8765/）
├─ vmagent/gpu/              引擎本体：16 个 .py 共 2,773 行，纯标准库
│  ├─ contract.py            输入契约：CSV/JSON → 节点与任务，拒绝什么
│  ├─ ledger.py queues.py clock.py     单节点账本 / 等待队列 / 事件堆与时间推进
│  ├─ placement.py preemption.py migration.py   放置 / 抢占 / 碎片整理
│  ├─ metrics.py             时间积分、事件流重建、summary()
│  ├─ environment.py         编排层：状态机 + 三个输出面
│  ├─ run.py matrix.py compare.py    命令行入口 / 并行策略矩阵 / 容差对比
│  ├─ dashboard.py static/   本机网页服务与前端
│  ├─ scenarios.py           从 scenarios/*/*/scenario.json 读内置场景清单
│  └─ spotgpu.py             SpotGPU 六个开关的登记表与默认值
├─ scenarios/                  00_INDEX.md 和 13 个子场景（2026-12-06 前名为 场景/）
│  ├─ 01_defragmentation/    碎片整理 4 组（100 台 H20）
│  ├─ 02_preemption/         抢占 4 组（19–30 台）
│  └─ 03_intensity/          GPU/CPU 强度 4 组（20 XPU-A + 10 H20）
│     每组 4 个文件：nodes.csv / tasks.csv / initial_placement.csv / scenario.json
├─ tools/                    21 个脚本：场景生成、公式校验、核对门、历史复现
├─ tests/                    104 项测试（pytest）
├─ experiments/              归档实验，**非冻结**，先读 experiments/README.md
│  ├─ preemption_20261107/   旧十场景 P0–P9 的脚本链（数据已移到仓库外）
│  └─ spotgpu_demo/          29 任务演示场景构造器
└─ outputs/                  运行产物，**整个目录 gitignored**
```

仓库外的两个相关目录（不在 git 里）：

| 目录 | 内容 |
|---|---|
| `../vmagentpro_旧场景备份/场景/` | 2026-11-29 重构前的旧九目录场景树。**历史复现脚本依赖它**，新 clone 没有 |
| `../vmagentpro_outputs_archive/20261206/` | 本次整理移出的 42 项 outputs 产物（约 2.28 GB），含 27 份核对日志。见其 README |
| `../vmagentpro准备工作/`、`../vmagentpro调研与改进方案/` | 中文交付文档与权威系统描述 |

> **上游那半棵树已经移除**（`schedvis/` 前端、`schedgym/` 的 CPU-NUMA 环境、
> `vmagent/{learners,modules,components,controllers,config,data,utils}` 与 `train.py` 等 RL 侧、
> `docs/source/`、`conda_env.yml`/`require_sched.txt`/`setup.py`）。删除前对上游已发布代码的实质
> 改动只有 17 行；这不是历史重写，`git checkout 1ffabd6 -- schedvis/` 随时取回，
> 其中值得抄的设计已逐条留档在 `README_GPU.md` §8.3 指向的那份清单里。
>
> **场景目录 2026-12-06 由 `场景/` 改名为 `scenarios/`**，索引由 `00_场景索引.md` 改为 `00_INDEX.md`，
> 至此仓库内所有目录与文件名均为英文。改名只动路径不动内容：`scenario.json` 的 `id`（如 `02_01`）
> 与目录名解耦，`--scene` 命令不变；CSV 字节不变，`.gitattributes` 的 `eol=lf` 规则同步换前缀。
> **历史文档里指向旧树（`场景/01_五场景A_E`、`场景/02_主场景F` 等）的引用保持原样**——
> 它们描述的是 `../vmagentpro_旧场景备份/` 里的备份，路径门靠 `场景/` 前缀把它们解析到备份。

---

## 三、环境要求

新 GPU 入口**只使用 Python 标准库**，推荐 Python 3.11，最低 Python 3.8。本机已在 **Python 3.12.7 / Windows** 上验证。

不需要安装 TensorFlow、PyTorch、Gym、stable-baselines 就能运行 GPU 页面或命令行入口。

原版训练环境的依赖清单（`conda_env.yml`、`require_sched.txt`，里面 `numpy==1.16.5`、`gym==0.10.9` 等版本很旧）已随上游那半棵树一起移除，不需要为运行本引擎安装它们；要参考时从 `1ffabd6` 取回。

---

## 四、快速开始

以下命令都在仓库根目录执行。

### 1. 运行测试

```bash
python -m unittest discover -s tests -p "test_gpu*.py" -v
```

测试覆盖调度、数据导入、迁移与抢占，以及场景清单一致性。

### 2. 命令行运行内置场景

```powershell
python -m vmagent.gpu.run --scene 03_01
python -m vmagent.gpu.run --scene 02_01
```

按编号运行会自动读取开窗背景布局和测量窗。省略编号时默认使用 03_01。

### 3. 启动网页界面

最简方式：双击项目根目录的 `launcher.bat`（2026-11-23 起它是唯一入口，`打开前端.bat`、`启动器.bat`、`start_dashboard.bat` 三个一行转调的壳已删除）。它会检查服务是否已在运行；没有就启动，然后自动用默认浏览器打开 `http://127.0.0.1:8765/`。启动后任务栏会出现一个最小化的 `VMAgent Dashboard` 命令行窗口，**不要关闭它**，关掉服务就停止。

也可以手动启动：

```bash
python -m vmagent.gpu.dashboard --port 8765
```

然后打开：

```text
http://127.0.0.1:8765/
```

页面支持：

- 从列表选择编号场景；
- 分别上传节点 CSV 和任务 CSV/JSON；
- 设置策略、时钟、队列规则、测量窗口、模拟上限、CPU 背景比例；
- 查看运行中状态、资源曲线、队列长度、任务明细；
- 下载 `summary.json`、`tasks.csv`、`events.csv`、`resource_history.csv`、`nodes_final.csv`、`run_manifest.json`。

网页服务只监听本机，不需要账号，也不会上传数据到远程。

---

## 五、输入格式

### 1. 节点 CSV

必需字段：

```csv
server_id,cluster_id,gpu_spec_public,gpu_count,cpu_capacity_cores
server_01,cluster_demo,H20,8,192
server_02,cluster_demo,H20,8,192
```

约束：

- `server_id` 不可重复；
- 所有节点必须属于同一个 `cluster_id`；
- `gpu_count`、`cpu_capacity_cores` 必须为正数；
- `gpu_spec_public` 是 GPU 型号标签（如 H20）；
- `asw_id`、快照日期等额外列可以存在，但不进入调度约束。

### 2. 任务 CSV / JSON

必需字段：

```csv
pod_id,gpu_spec_public,gpu_request,cpu_request_cores,submit_time_sec,service_sec
pod_01,H20,0.19,5,0,68.214
pod_02,H20,2,8,0.3,12.5
```

约束：

- `pod_id` 在本次输入中唯一；同一个 Pod 的跨小时重复观测必须先在上游去重；
- `submit_time_sec` 为相对实验开始的提交时刻，允许 0，不可为负；
- `service_sec` 必须大于 0；它是“实际开始执行后需要的服务时长”，不是“提交到完成”的墙钟跨度；
- `gpu_request`、`cpu_request_cores` 可为小数；
- `gpu_request>0` 的任务必须提供 `gpu_spec_public` 或 JSON 的 `allowed_gpu_types`；
- 如果任务带 `cluster_id`，必须与节点池的 `cluster_id` 一致；
- 原始的 `server_id` 只作为来源记录，不绑定新实验的目标节点；
- 不能直接把“只有资源需求、没有 `submit_time_sec`/`service_sec`”的清单当作可运行任务表。

JSON 可以是任务数组，也可以是 `{"tasks": [...], "measurement_window_sec": [0, 120], "gpu_capacity": 160, "cpu_capacity_cores": 3840}` 这种对象。若 JSON 中声明了容量，必须与节点表一致。

---

## 六、调度模型与规则

### 1. 资源账本

- 每台节点维护 `free_gpu` 和 `free_cpu`；
- GPU 请求按“等价份额”扣减，支持小数；
- 任务必须同一台节点同时满足 GPU 与 CPU 请求；
- 每次分配/释放都做资源守恒检查；
- 完成后只释放该任务实际占用的资源。

### 2. 时间与队列

- 任务在 `submit_time_sec` 到达；
- 到达时若暂时没有可用节点，进入等待队列，不预占资源；
- 资源释放后重试等待队列；
- 同一模拟时刻先处理完成释放，再处理新到达，然后放置；
- `backfill`：按等待顺序寻找可放任务，允许后来的小任务越过暂时放不下的任务；
- `fcfs`：严格等待队首，但永久不可能的任务仍会被拒绝，避免堵死队列。

### 3. 拒绝条件

任务在空节点上也无法满足时，标记 `rejected`，原因包括：

- `gpu_model_unavailable`：没有匹配型号的节点；
- `gpu_request_exceeds_single_node`：GPU 请求超过单节点容量；
- `cpu_request_exceeds_single_node_after_background`：扣除 CPU 背景后超过单节点容量；
- `joint_request_never_fits_one_node`：GPU/CPU 单独都够但联合放不下。

本版不做跨节点 gang placement。

### 4. 放置策略

五个名字**不是五个同类**，按"对碎片做什么"分两组：

**防碎片（放置时打包）**

- `best_fit`：分配后**归一化剩余 GPU+CPU 之和**最小的节点。评分式
  `S_j = (free_gpu_j − g)/G_j + (free_cpu_j − c)/C_j`，取 `argmin`，平分取节点下标小者。
- `spotgpu`：论文 §4.2.1 的三准则字典序排序（打包 → 同类共置 → 驱逐历史），默认还开启 HP 抢占 LP。
  **它是一个六旋钮空间，默认值才是论文的 SpotGPU**，全表见 `README_GPU.md` §8.1。

**对照基线（不优化碎片）**

- `first_fit`：第一个可用节点，不做优化；
- `random`：固定种子随机，是"聪明策略必须超过的下限"；
- `worst_fit`：`best_fit` 评分**取负**，故意把任务打散、**制造碎片**。它不是候选策略，
  而是让"打包能减碎片"这句话可被证伪的反面对照。实测 01_02（100 台同构 H20）：
  stranded GPU 时间占比 6.858% vs `best_fit` 2.662%，**2.58 倍**。

> **`best_fit` 不等于默认 `spotgpu`。** 前者归一化且看 CPU，后者只看空闲 GPU **绝对卡数**、
> 另加两个平局裁决。实测四个真实场景切片、每片 4000 次放置决策，两者差 **3825–3999 次**。
> `best_fit` 只等于 `spotgpu` 在 `{preemption: off, placement_terms: ("packing",),
> placement_cpu_aware: "sum"}` 这个**非默认**旋钮点上（32,000 条决策逐条全等）。

**事后补救**是另一条正交轴：`--migration`（见 `README_GPU.md` §8.2）。
**它不是论文 §4.1 的 IPC**，出处与差异见 `vmagent/gpu/migration.py` 头部与
`../vmagentpro准备工作/仓库结构与调度策略说明.md`。

### 5. 时钟

- `fast`：直接推进模拟时间，不等待墙钟；适合功能检查、批量比较。
- `realtime`：按墙钟节奏推进，`--speed 10` 表示 1 秒墙钟推进 10 秒模拟时间；系统唤醒和调度计算会带来少量时间差。

### 6. 测量窗口

`--measurement-seconds` 设置 `[0, seconds]` 的测量窗口；也可在任务 JSON 中提供 `measurement_window_sec`。提供负载和资源预留率都按该窗口积分。

- `offered_gpu_ratio` / `offered_cpu_ratio`：按输入的提交时间与服务时间计算的“理想提供负载”；
- `reserved_gpu_ratio` / `reserved_cpu_ratio`：实际分配/释放事件的积分；
- 两者都不是 GPU SM 利用率或 CPU 实际执行利用率。

---

## 七、场景设计及对照

01 扩展 S1–S4 的碎片布局与到达波次；02 在 F/P2 和独立 H20、XPU-D 窗口上对照抢占；03 固定 F 的到达时刻与机型，交叉校准 GPU、CPU 压力档。每组约 12 万条正式到达。服务器、输入字段、开窗背景与构造公式见[场景索引](scenarios/00_INDEX.md)。

## 八、输出文件怎么看

每次运行输出 6 个文件：

| 文件                     | 内容                                                                                 |
| ------------------------ | ------------------------------------------------------------------------------------ |
| `summary.json`         | 任务计数、完成/拒绝/未完成、模拟与墙钟时间、提供负载、资源预留率、等待统计、峰值队列 |
| `tasks.csv`            | 每个 Pod 的最终状态、分配节点、提交/开始/完成时间、等待时间、拒绝原因                |
| `events.csv`           | 到达、开始、完成、拒绝、结束事件                                                     |
| `resource_history.csv` | 事件时间线上的 GPU/CPU 预留、等待队列、完成数                                        |
| `nodes_final.csv`      | 运行结束时各节点剩余 GPU/CPU；正常排空应恢复满容量                                   |
| `run_manifest.json`    | 本次输入文件、策略、队列规则、随机种子、任务元数据                                   |

常见判断：

- `end_reason = drained` 且 `unfinished = 0`：所有任务已完成或已明确拒绝，正常排空；
- `end_reason = max_sim_time`：达到模拟时间上限，仍有未完成任务；
- `rejected > 0`：查看 `tasks.csv` 的 `rejection_reason`；
- `reserved_*` 是资源预留率，不是实际利用率；
- `offered_*` 是输入的理想提供负载，可能高于实际预留率（有等待时）。

---

## 九、常见问题

**No module named vmagent**
请从仓库根目录运行 `python -m vmagent.gpu.run ...`，不要进入 `vmagent/` 子目录运行。

**自定义输入达到模拟时间上限**
使用 `--scene` 会加载该场景的时间上限。用 `--nodes` 与 `--tasks` 指定文件时，根据最晚到达、服务尾部和可能的等待量设置 `--max-sim-time`。

**网页打不开**
确认启动终端仍在运行，端口与 URL 一致；默认 `http://127.0.0.1:8765/`。如果端口被占用，换 `--port 8766`。

**任务被拒绝**
看 `tasks.csv` 的 `rejection_reason`。单任务必须能放进一台节点，不能只看 20 台的总容量。

**在哪查看场景编号和复现命令**
见[场景索引](scenarios/00_INDEX.md)。

**为什么 fast 和 realtime 结果略有差异**
fast 使用精确事件时刻；realtime 包含线程唤醒、调度计算和系统计时粒度，短任务会有毫秒级差异。

**旧 DQN/PPO/SAC 能直接用吗**
不能。旧模型的动作空间是 2N 个 NUMA 动作，新环境是 N 个服务器动作；需要适配网络、掩码、终止转移和奖励后重新训练。

---

## 十、测试与复现

```powershell
python -m unittest discover -s tests -q
python tools/verify_metric_formulas.py
python -m vmagent.gpu.run --scene 01_02
```

从原始 Parquet 重建整套输入的命令见[场景索引](scenarios/00_INDEX.md)。

## 十一、已知限制

1. **不是 GPU 执行模拟器**：GPU 请求只是资源账本中的份额，不模拟 SM、显存带宽、算子性能或多卡通信。
2. **不建模显存、RAM、NUMA、ASW**：这些字段即使出现在输入中，也不进入约束。
3. **不做 gang scheduling**：多机任务不会被拆成跨节点 gang；单个 Pod 必须能放进一台节点。
4. **CPU-only 任务时长可能是近似值**：CPU-only Pod 的服务时长取观测出现时段，规则见场景索引。
5. **fast 与 realtime 的时间语义不同**：fast 用于逻辑验证；realtime 用于观察真实节奏，不能保证亚毫秒精度。
6. **旧 RL 训练代码未适配新动作空间**：需要重新训练，不能直接加载原权重。
7. **场景负载是请求口径**：`offered_*` 不是实测利用率；>100% 表示需求超容，不表示实际运行到 100% 以上。

---

## 十二、来源与许可

- 原始项目：https://github.com/mail-ecnu/VMAgent
- 本分支：https://github.com/vmagentpromax/vmagentpro
- 初始版本基于 commit：`cb828fdd153afae208558d006acbc59ddb2e64c5`；后续中文文档与前端改版在 `main` 分支。
- 许可证：MIT（见 [LICENSE](LICENSE)）

其他运行参数见 [GPU 调度说明](README_GPU.md)。
