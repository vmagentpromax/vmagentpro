# experiments/ —— 归档实验，不是生产代码

这个目录下的脚本是**历史实验的现场记录**，与 `vmagent/gpu/` 的生产引擎分开存放。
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

## 子目录与已移出的部分

### `preemption_20261107/` —— 只保留承重的两个文件

2026-12-06 整理后，这里**只剩 `harness.py` 与 `test_harness.py`**。
其余 11 个一次性脚本（`run_suite.py`、`build_scenarios.py`、`extract_real15d.py`、
`scan_dataset.py`、`add_capacity_control.py`、`migrate_p0_strict_warmup.py`、`audit_warmup.py`、
`validate_suite.py`、`report_all_scenarios.py`、`finalize_report.py`、`write_scenario_readmes.py`）
已移出本仓库（不随仓库上传）。

**为什么留这两个**：`tools/verify_spotgpu_variants.py`、`tools/audit_metric_derivations.py`、
`tests/test_gpu_environment.py`、`tests/test_spotgpu_demo_scene.py` 四处
`sys.path.insert` 后 `import harness`。搬走 harness 会让验证门和测试在**新 clone 上直接失败**，
所以它是承重件、属于"要上传的东西"，不是归档垃圾。

| 留下的文件 | 作用 |
|---|---|
| `harness.py` | `ExperimentEnv`：六个命名变体的显式实现 + 事件派生指标（`evaluate()`）。**非冻结，见上**。它的窗口口径（300 秒启动率、窗末完成率、窗内抢占损失）现在由 `vmagent/gpu/metrics.py` 的 `main_metrics()` 承担；两者在全 GPU、窗口被完整观察的样本上逐字段一致（由 `tests/test_gpu_environment.py` 钉住），归档口径含纯 CPU 任务且按窗尾判定观察期，混合或截断样本上不等价 |
| `test_harness.py` | harness 的自测（`unittest`，不由 pytest 发现） |

移走的 11 个脚本各自的作用（历史参考，原件不随仓库上传）：

| 脚本 | 作用 |
|---|---|
| `run_suite.py` | 跑整矩阵，记 `run_manifest.json`（任务/节点/核心/harness 的 SHA256） |
| `build_scenarios.py` | 从 trace 构造旧十场景。**与 `tools/build_scenarios.py` 同名但不同物**，见下节 |
| `extract_real15d.py` | 读一个独立筛选的真实窗口的全部 360 小时，带原始 provenance |
| `scan_dataset.py` | 全数据集覆盖审计与逐日原始快照；不改原始数据 |
| `add_capacity_control.py` | 保留后段 H20 GPU 任务，把池容量作为显式受控因子 |
| `migrate_p0_strict_warmup.py` | 一次性迁移：把已有 P0 套件改成「仿真开窗前已占用」 |
| `audit_warmup.py` | 核验 no-preempt 各组的窗前到达与边界占用 |
| `validate_suite.py` | 套件自校验（哈希） |
| `report_all_scenarios.py` | 生成可比、全出处的 Markdown 报告 |
| `finalize_report.py` | 收集全部已完成运行并审计 provenance；追加实验后重跑 |
| `write_scenario_readmes.py` | 为每个生成场景写详细、实测的 README |

**历史预设及别名**（`harness.py:7` 的 `POLICIES`）：
`hp_first`、`no_preempt`、`random_victim`、`paper_baseline`、`no_history`；
旧名 `paper_cost`（= `hp_first`）与 `legacy_spotgpu`（= 空 override，即默认）仍可接受。

归档报告继续使用 `--spotgpu-variant`。其中 `hp_first`、`paper_cost` 及四个旧消融预设都开启 HP GPU 优先尝试。
新实验用 `--spotgpu-ablation` 选消融，用 `--spotgpu-hp-first-queue` 独立选择 HP 优先，默认关闭。
`tools/verify_spotgpu_variants.py` 逐一核对五个历史预设和两个别名的事件、任务记录与汇总结果。

### `spotgpu_demo/` —— 已整体移出（2026-12-06）

`build_demo_scene.py` 已移出本仓库（不随仓库上传）。
它构造的 29 任务演示场景（3 台 XPU-A / 24 GPU / 5 HP + 24 LP）数据也不在仓库内。
没有任何代码 import 它，移走不影响测试与门。

它当年的用途：在小组会上演示抢占代价函数的作用
（cost 选择 1,210.5 GPU·秒浪费 vs random 选择 9,906.1，8.2 倍）。

---

## `build_scenarios.py`：仓库内只有一份

| 路径 | 行数 | 建什么 | 输出 |
|---|---:|---|---|
| `tools/build_scenarios.py` | 463 | **当前 12 个基准子场景**（碎片整理 4 + 抢占 4 + 强度 4） | `scenarios/01_defragmentation`、`scenarios/02_preemption`、`scenarios/03_intensity` |

历史上 `experiments/preemption_20261107/` 里曾有一份同名脚本建旧十场景 P0–P9，
2026-12-06 已移出仓库。两者不是重复实现（M28「脚本去重」在这一对上不适用）；
现在仓库内只剩 `tools/` 这一份，不再有跑错同名脚本的歧义。

跑当前场景用：

```bash
python tools/build_scenarios.py --data /path/to/cluster-trace-gpu-v2026 --out outputs/scenarios_rebuilt
```

需要 `duckdb`（`pip install duckdb`）；**跑现成场景不需要**，只用标准库。

---

## 复现前提：一个不在 git 里的外部依赖

两套脚本都通过 `tools/legacy_scenarios.py` 定位旧数据：

```
默认：仓库外的历史归档目录（新 clone 不存在）
覆盖：环境变量 VMAGENTPRO_LEGACY_SCENES
```

**新 clone 没有这个目录。** `tools/verify_golden_runs.py` 与 `tools/benchmark_runner.py`
现在会在入口处调用 `require_legacy_scenarios()`，给出一条可操作的报错而不是深处抛
`FileNotFoundError`。其余脚本仍可能静默失败，跑之前先确认目录存在。

---

## 与生产代码的边界

- 这里的东西**不被 `vmagent/gpu/` import**，方向是单向的：`harness.py` → 引擎。
- 唯一的例外是 `tools/verify_spotgpu_variants.py`，它**故意**同时 import 两侧来做对比。
- 指标公式由 `tools/verify_metric_formulas.py` 以 47 项断言钉住；
  `harness.evaluate()` 保有自己的 `percentile` 实现是**故意的**（归档结果记了它的哈希），
  一致性由测试钉住而不是靠合并。
