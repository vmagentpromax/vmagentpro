# VMAgentPro

**A timed GPU/CPU scheduling simulator built on the Alibaba ASI v2026 cluster trace.**
面向阿里 ASI v2026 轨迹的 **GPU + CPU 时序资源调度仿真器**：离散事件、纯 Python 标准库、可逐字段核对。

仓库地址：<https://github.com/vmagentpromax/vmagentpro>（上游基线：[mail-ecnu/VMAgent](https://github.com/mail-ecnu/VMAgent) `1ffabd6`）

---

## 30 秒跑起来

```powershell
# 方式一：双击仓库根目录的 launcher.bat（起网页并打开 http://127.0.0.1:8765/）

# 方式二：命令行跑一次实验
python -m vmagent.gpu.run --scene 02_01
```

不需要 numpy / pandas / torch / gym / TensorFlow；推荐 Python 3.11，最低 3.8。

当前内置 01 碎片整理、02 抢占、03 GPU/CPU 强度三类实验，含 12 个基准场景及 `02_02_cold` 无预热对照，每组约 12 万条正式到达。选机、开窗背景、时间重建及对照命令见[场景索引](scenarios/00_INDEX.md)。

## 五项任务验收

| 任务 | 验收入口 | 检查结果 |
| --- | --- | --- |
| 1. 可配置场景生成 | 按[配置与运行指南](docs/synthetic-scenarios.md)分别使用 JSON 和 YAML 配置。修改节点数、机型配比、GPU / CPU 负载、优先级、突发波次和初始碎片。 | 检查 `nodes.csv`、`tasks.csv`、`initial_placement.csv` 和 `scenario.json`。网页合成场景运行完成后，也可通过「本次生成的场景文件」查看或下载。 |
| 2. 小 / 中 / 大及综合场景 | 在[合成场景套件](docs/synthetic-scenario-suite.md)选择 30、150、600 或 1,000 台预设，并复现综合场景。 | 核对各规模的机型与卡数，并在综合场景的 `summary.json` 和 `events.csv` 中核对碎片阻塞、抢占和 GPU / CPU 双高压。 |
| 3. 网页配置与统一指标 | 启动下方的实验台，选择合成场景预设，修改场景参数，再从策略列表选择策略并运行。 | 在「运行与指标」中检查资源效率、服务质量、调度代价，并下载 `metrics.json` 核对。 |
| 4. 交互回放与分叉对比 | 在实验台选择综合预设和 `Unified Cost-Aware`，勾选「记录决策以启用回放与分叉」。运行结束后进入「回放与对比」。 | 测试播放、暂停、前后单步和关键事件跳转。检查每台服务器的 GPU / CPU 占用、碎片分布和候选评分，点击「改选并对比」查看同一决策前状态的两条后续曲线。 |
| 5. 规模扩展性压测 | 按[规模压测报告](docs/synthetic-scale.md)运行下方命令，或追加 `--sizes 30 150` 快速验收。Windows 需安装 `psutil`。 | 在 `outputs/scale/scale.json` 核对 5 种规模 × 3 种拓扑 × 2 种记录模式的耗时、峰值内存和日志大小。 |

在仓库根目录运行对应命令。实验台地址为 [http://127.0.0.1:8765/](http://127.0.0.1:8765/)。

```powershell
python -m vmagent.gpu.dashboard
```

```powershell
python -m tools.unified_scale --output outputs/scale
```

## 输入与输出

| | 内容 |
|---|---|
| **输入** | `nodes.csv`（每台节点一行：`server_id, cluster_id, gpu_spec_public, gpu_count, cpu_capacity_cores[, asw_id]`）、`tasks.csv`（每个 pod 一行：GPU/CPU 请求、到达时刻、服务时长、机型白名单、优先级…）、`initial_placement.csv`（`pod_id, server_id`，开窗第 0 秒的在运行布局）和 `scenario.json`（场景参数与来源） |
| **输出** | `summary.json`（整局指标）、`tasks.csv`（每任务）、`events.csv`（每事件，带当时账本快照）、`resource_history.csv`、`nodes_final.csv`、`run_manifest.json`（含环境戳） |

字段逐条含义、以及"哪些比率的分母是什么"见 [`README_GPU.md`](README_GPU.md)。

## 有哪些策略

四条正交轴，命名策略只是轴上的点：

| 轴 | 取值 |
|---|---|
| 队列规则 | `fcfs` / `backfill`（+ SpotGPU 的 `hp_first_queue` 子开关） |
| 放置规则 | `first_fit` / `best_fit` / `worst_fit` / `random` / SpotGPU 三项字典序排序 |
| SpotGPU 抢占 | 成本感知抢占。HP GPU 优先尝试默认关闭，可单独开启。消融从同一主策略出发 |
| 碎片整理 | `none` / `one_move` / `cheap_multi` / `first_multi` × 四个"迁移期间资源怎么算"的语义开关 |

**五个放置名按"对碎片做什么"分两组，不是五个同类：**

| 组 | 策略 | 作用 |
|---|---|---|
| **防碎片**（放置时打包） | `best_fit`、`spotgpu` | 归一化双资源装紧 / 论文三准则（打包＋同类共置＋驱逐历史） |
| **对照基线**（不优化碎片） | `first_fit`、`random`、`worst_fit` | 不优化 / 随机下限 / **故意制造碎片**的反面基线 |
| **事后补救**（正交轴） | `--migration` | 响应式碎片整理，可叠加在任一放置策略上 |

两条容易读错、已实测钉住的边界：

- **`best_fit` ≠ 默认 `spotgpu`。** 四个真实场景切片、每片 4000 次放置决策，两者差 **3825–3999 次**。
  `best_fit` 只等于 `spotgpu` 在 `{preemption:off, terms:("packing",), cpu_aware:"sum"}` 这个非默认点上。
- **`--migration` 不是论文 §4.1 的 IPC。** 它移植自合作者独立设计的响应式引擎，
  在触发、目标、搜索深度、分组、迭代、停机假设、locked 约束七个维度上都与 IPC 不同，
  **数字不可对标 IPC 的 20.2%**。

**出处**：只有 `spotgpu` 的三准则出自阿里 OSDI'26 §4.2.1（其"任务打包"准则原文写明
"to limit fragmentation"），且是按论文文字自写实现——官方发布只有数据与图表脚本、无调度器代码。
`best_fit`/`worst_fit`/`first_fit`/`random` 是经典启发式，无论文出处。
论文 §4.1 自己的两个防碎片机制（IPC、拓扑感知分配）**均未实现**（M23 / M24）。

SpotGPU 的队列开关、消融命令与高级参数见 [`README_GPU.md`](README_GPU.md)。

## 核对场景与指标

```powershell
python -m unittest discover -s tests -q
python tools/evaluate_scenarios.py --only 01_03 02_04 03_04 --workers 2
python tools/verify_metric_formulas.py     # 47 项：把文档里的公式当断言跑
python tools/check_referenced_paths.py --quiet
python tools/check_doc_line_references.py --quiet   # 文档行号引用是否还有效
```

## 致谢与许可

本项目基于 [MAIL, East China Normal University](https://mail-ecnu.cn) 开源的
[VMAgent](https://github.com/mail-ecnu/VMAgent)，在其旁新增了一个独立的 GPU/CPU 时序调度引擎
（`vmagent/gpu/`）。上游代码保留在本仓库的 git 历史中。许可见 [`LICENSE`](LICENSE)。

**三份 README 分工，不重复**：本文件是首页；[`README_CN.md`](README_CN.md) 是中文使用指南
（目录结构、输入格式、调度模型、输出、限制）；[`README_GPU.md`](README_GPU.md) 是 GPU 引擎
**参考手册**（SpotGPU 六开关全表、迁移开关、网页界面、接入自己的策略、代码位置）。
归档实验先读 [`experiments/README.md`](experiments/README.md)——**那里的 harness 不是冻结的**。
