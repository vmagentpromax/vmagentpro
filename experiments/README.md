# experiments/ —— 归档实验，不是生产代码

这个目录下的两套脚本是**历史实验的现场记录**，与 `vmagent/gpu/` 的生产引擎分开存放。
读之前请先看下面这条警告，它会决定你能不能引用这里跑出来的数字。

---

## ⚠ 最重要的一条：`harness.py` 不是冻结的

`preemption_20261107/harness.py` 里写的是：

```python
class ExperimentEnv(GpuSchedEnv):
```

它**继承当前工作树里的引擎**。所以今天重跑那套十场景实验，得到的是
**「今天的引擎 + 当年的旋钮组合」**，不是 2026-11-07 那天的数字。

后果与应对：

| 问题 | 应对 |
|---|---|
| 「重跑 = 当年数字」这句话**不成立** | 引用归档数字时以归档的 `summary.json` / `run_manifest.json` 为准，不要以重跑结果为准 |
| 引擎改动可能悄悄改变策略语义 | 跑 `python tools/verify_spotgpu_variants.py`。它**同时**跑 harness 侧与纯旋钮侧，逐字段对比 events / records / summary，引擎一改就会立刻暴露成 DIFF |
| 归档结果记了 `harness_sha256` | 那是**当时那份 harness 的哈希**，与今天工作树里的不同就是不同，不要试图「对齐」它 |

`harness.py` 要不要并入共享模块，是未解决问题清单里的 **A6**，需要用户认可这个长期状态，
**尚未决定**。在此之前保持现状：不并入、不冻结、用验证门盯住。

---

## 两个子目录

### `preemption_20261107/` —— 十场景抢占实验（P0–P9）

2026-11-07 那轮 SpotGPU 抢占评测的完整脚本链。**场景数据已不在仓库里**：
2026-11-29 的场景重构用 `场景/02_preemption/` 下四个子场景取代了它，
旧的 P0–P9 原始输入移到了 `../../vmagentpro_旧场景备份/场景/03_碎片整理与十场景/十场景抢占实验存档_20261111/`。

| 脚本 | 作用 |
|---|---|
| `harness.py` | `ExperimentEnv`：六个命名变体的显式实现 + 事件派生指标（`evaluate()`）。**非冻结，见上** |
| `run_suite.py` | 跑整矩阵，记 `run_manifest.json`（任务/节点/核心/harness 的 SHA256） |
| `build_scenarios.py` | 从 trace 构造受控场景。**与 `tools/build_scenarios.py` 同名但不同物**，见下节 |
| `extract_real15d.py` | 读一个独立筛选的真实窗口的全部 360 小时，带原始 provenance |
| `scan_dataset.py` | 全数据集覆盖审计与逐日原始快照；不改原始数据 |
| `add_capacity_control.py` | 保留后段 H20 GPU 任务，把池容量作为显式受控因子 |
| `migrate_p0_strict_warmup.py` | 一次性迁移：把已有 P0 套件改成「仿真开窗前已占用」 |
| `audit_warmup.py` | 核验 no-preempt 各组的窗前到达与边界占用 |
| `validate_suite.py` | 套件自校验（哈希） |
| `test_harness.py` | harness 的单元测试（`unittest`，不是 pytest） |
| `report_all_scenarios.py` | 生成可比、全出处的 Markdown 报告 |
| `finalize_report.py` | 收集全部已完成运行并审计 provenance；追加实验后重跑 |
| `write_scenario_readmes.py` | 为每个生成场景写详细、实测的 README |

**六个命名变体**（`harness.py:7` 的 `POLICIES`）：
`legacy_spotgpu`、`no_preempt`、`paper_cost`、`random_victim`、`paper_baseline`、`no_history`。

其中两个名字**已弃用但仍保留**，原因见 `vmagent/gpu/spotgpu.py` 的 `VARIANTS` 上方注释：
`legacy_spotgpu` 是空 override（等于默认），`paper_cost` 名不副实（只差 `hp_first_queue`，
而论文没给全局队列纪律）。**不能在这里改名**：`harness.py` 用字面字符串分派
（`if self.variant == 'legacy_spotgpu'` 等），而 `tools/verify_spotgpu_variants.py`
遍历 `list(VARIANTS)` 并把每个名字喂给这个 harness。改名会打断 6/6 复现门。

### `spotgpu_demo/` —— 29 任务演示场景

`build_demo_scene.py` 构造 `场景/04_演示场景/spotgpu_demo_20261121/`（现已移到外部备份）：
29 任务 / 3 台 XPU-A / 24 GPU / 5 HP + 24 LP。用来在小组会上演示抢占代价函数的作用
（cost 选择 1,210.5 GPU·秒浪费 vs random 选择 9,906.1，8.2 倍）。

---

## 两个 `build_scenarios.py` 同名不同物

| 路径 | 行数 | 建什么 | 输出 |
|---|---:|---|---|
| `tools/build_scenarios.py` | 463 | **当前 12 个子场景**（碎片整理 4 + 抢占 4 + 强度 4） | `场景/01_defragmentation`、`场景/02_preemption`、`场景/03_intensity` |
| `experiments/preemption_20261107/build_scenarios.py` | 177 | **旧十场景 P0–P9** | 外部备份里的十场景目录 |

它们**不是重复实现，不能合并**（M28「脚本去重」在这一对上不适用）。名字相同只是历史遗留，
容易让人跑错。要消除歧义应该改名而不是合并，但改名会动到归档实验的复现命令，
所以本轮**只在文档里写明区别**，不改文件名。

跑当前场景用：

```bash
python tools/build_scenarios.py --data D:/cluster-trace-gpu-v2026 --out outputs/scenarios_rebuilt
```

需要 `duckdb`（`pip install duckdb`）；**跑现成场景不需要**，只用标准库。

---

## 复现前提：一个不在 git 里的外部依赖

两套脚本都通过 `tools/legacy_scenarios.py` 定位旧数据：

```
默认：../vmagentpro_旧场景备份/场景/
覆盖：环境变量 VMAGENTPRO_LEGACY_SCENES
```

**新 clone 没有这个目录。** `tools/verify_golden_runs.py` 与 `tools/benchmark_runner.py`
现在会在入口处调用 `require_legacy_scenarios()`，给出一条可操作的报错而不是深处抛
`FileNotFoundError`。其余脚本仍可能静默失败，跑之前先确认目录存在。

---

## 与生产代码的边界

- 这里的东西**不被 `vmagent/gpu/` import**，方向是单向的：`harness.py` → 引擎。
- 唯一的例外是 `tools/verify_spotgpu_variants.py`，它**故意**同时 import 两侧来做对比。
- 指标口径以 `vmagentpro调研与改进方案/01_现状梳理/调度策略全集与评价指标口径.md` 为准；
  `harness.evaluate()` 保有自己的 `percentile` 实现是**故意的**（归档结果记了它的哈希），
  一致性由测试钉住而不是靠合并。