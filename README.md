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

## 输入与输出

| | 内容 |
|---|---|
| **输入** | `nodes.csv`（每台节点一行：`server_id, cluster_id, gpu_spec_public, gpu_count, cpu_capacity_cores[, asw_id]`）、`tasks.csv`（每个 pod 一行：GPU/CPU 请求、到达时刻、服务时长、机型白名单、优先级…）、`initial_placement.csv`（`pod_id, server_id`，开窗第 0 秒的在运行布局）和 `scenario.json`（场景参数与来源） |
| **输出** | `summary.json`（整局指标）、`tasks.csv`（每任务）、`events.csv`（每事件，带当时账本快照）、`resource_history.csv`、`nodes_final.csv`、`run_manifest.json`（含环境戳） |

字段逐条含义、以及"哪些比率的分母是什么"见 [`README_GPU.md`](README_GPU.md) 与
`vmagentpro调研与改进方案/01_现状梳理/` 下两份权威文档。

## 有哪些策略

四条正交轴，命名策略只是轴上的点：

| 轴 | 取值 |
|---|---|
| 队列规则 | `fcfs` / `backfill`（+ SpotGPU 的 `hp_first_queue` 子开关） |
| 放置规则 | `first_fit` / `best_fit` / `worst_fit` / `random` / SpotGPU 三项字典序排序 |
| SpotGPU 开关 | `preemption`、`victim_selection`、`victim_prefix`、`hp_first_queue`、`placement_terms`、`placement_cpu_aware` |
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

完整清单、每个策略的目标函数与评价指标见
[`../vmagentpro准备工作/仓库结构与调度策略说明.md`](../vmagentpro准备工作/仓库结构与调度策略说明.md)。

## 核对场景与指标

```powershell
python -m unittest discover -s tests -q
python tools/evaluate_scenarios.py --only 01_03 02_04 03_04 --workers 2
python tools/verify_metric_formulas.py     # 47 项：把文档里的公式当断言跑
python tools/check_referenced_paths.py --quiet
python tools/check_doc_line_references.py --quiet   # 文档行号引用是否还有效
```

## 与上游 VMAgent 的关系

本项目 = 上游 VMAgent + 一个全新写的 GPU/CPU 时序引擎（`vmagent/gpu/`，16 个 .py 共 2,773 行）。
删除上游残留之前，对上游已发布代码的实质改动只有 **17 行**。

**2026-11-22 起，上游那半棵树已从工作树移除**（`schedvis/` 前端、`schedgym/` 与 `vmagent/schedgym/`
的 CPU-NUMA 环境、`vmagent/{learners,modules,components,controllers,config,data,utils}` 与
`train.py`/`test.py`/`baselines.py` 的强化学习侧、`docs/source/` sphinx 文档、
`conda_env.yml`/`require_sched.txt`/`setup.py`）。理由：本项目做的是 GPU 算力调度，
那套 RL/CPU-NUMA 代码不再相交，留着只会让人误以为这里有两套可用的系统。

这不是历史重写：111 个文件都还在 git 里，随时取回——

```bash
git show 1ffabd6:schedvis/dashboard/callbacks.py     # 看原文
git checkout 1ffabd6 -- schedvis/ vmagent/config/    # 整目录取回
```

删除前已把其中**值得抄的设计**逐条留档（含路径行号与对应用途）：
`vmagentpro调研与改进方案/02_外部调研/原版VMAgent可借鉴点_删除前逐条抄下的清单.md`。

感谢 [MAIL, East China Normal University](https://mail-ecnu.cn) 开源 VMAgent；
许可见 [`LICENSE`](LICENSE)。

**三份 README 分工，不重复**：本文件是首页；[`README_CN.md`](README_CN.md) 是中文使用指南
（目录结构、输入格式、调度模型、输出、限制）；[`README_GPU.md`](README_GPU.md) 是 GPU 引擎
**参考手册**（SpotGPU 六开关全表、迁移开关、网页界面、接入自己的策略、代码位置）。
归档实验先读 [`experiments/README.md`](experiments/README.md)——**那里的 harness 不是冻结的**。
