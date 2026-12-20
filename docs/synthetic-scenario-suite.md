# 合成场景套件

预设位于 `examples/scenario_suite/`，使用[任务 1 的场景生成器](synthetic-scenarios.md)。表中的卡数是每台服务器的 GPU 卡数，GPU/CPU 负载只统计正式到达任务。

| 预设 | 台数 | 机型与单机卡数 | GPU / CPU 目标负载 |
| --- | ---: | --- | --- |
| `small_30.json` | 30 | H20 20 台（8 卡），XPU-D 10 台（4 卡） | 80% / 80% |
| `medium_150.json` | 150 | H20 50 台（8 卡），XPU-D 75 台（4 卡），XPU-A 25 台（2 卡） | 80% / 104% |
| `large_600.json` | 600 | H20 300 台（8 卡），XPU-D 200 台（4 卡），XPU-A 100 台（2 卡） | 104% / 80% |
| `large_1000.json` | 1000 | H20 100 台（8 卡），XPU-D 300 台（4 卡），XPU-A 100 台（2 卡），XPU-B 500 台（8 卡） | 104% / 104% |
| `combined_30.yaml` | 30 | H20 20 台（8 卡），XPU-D 10 台（4 卡） | 104% / 104% |

在仓库根目录生成任一规模的预设，例如：

```text
python -m tools.generate_scenario examples/scenario_suite/medium_150.json --out outputs/suite/medium_150
```

综合预设开局占用 100 张卡，剩余 100 张分散在 30 台机器上。初始任务是低优先级，随后到达的任务中有约 20% 为高优先级，并在 60–80 秒和 300–315 秒安排两波突发。用 SpotGPU 策略运行综合预设：

```text
python -m pip install PyYAML
python -m tools.generate_scenario examples/scenario_suite/combined_30.yaml --out outputs/suite/combined_30
python -m vmagent.gpu.run --nodes outputs/suite/combined_30/nodes.csv --tasks outputs/suite/combined_30/tasks.csv --initial-placement outputs/suite/combined_30/initial_placement.csv --clock fast --policy spotgpu --queue-policy backfill --measurement-seconds 600 --max-sim-time 10000 --output outputs/suite/combined_30_run
```

本次运行完成了 3193 个任务，无拒绝或未完成任务。在同一次运行中：

- `summary.json` 的 `block_classification.first_attempt_classes.fragmentation` 为 18，表示有 18 个任务第一次分类时因碎片而无法启动。
- `events.csv` 有 89 条 `preempt` 事件，全部发生在 0–600 秒测量窗口内。
- 按事件时间积分，GPU 与 CPU 的资源分配比例同时达到各自总容量 90% 的时间为 537.79 秒。连续区间为仿真第 62.21 秒至测量窗口的第 600 秒；有 86 次抢占在发生前的账本状态已达到这一双高压阈值。平均分配比例分别为 GPU 96.65%、CPU 92.82%。

三个现象来自同一轮仿真。碎片分类以任务首次观察到的阻塞为统计口径，已有结果只提供汇总计数。各规模预设均已生成并通过输入加载校验。

不同规模、机型和单机卡数的快跑与回放记录成本见[合成集群规模压测](synthetic-scale.md)。
