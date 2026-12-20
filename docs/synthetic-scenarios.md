# 配置生成 GPU/CPU 场景

在仓库根目录运行以下命令。示例生成 20 台 8 卡 H20 和 10 台 4 卡 XPU-D。生成过程只读配置文件。

```text
python -m tools.generate_scenario examples/synthetic_30.json --out outputs/synthetic_30
python -m vmagent.gpu.run --nodes outputs/synthetic_30/nodes.csv --tasks outputs/synthetic_30/tasks.csv --initial-placement outputs/synthetic_30/initial_placement.csv --clock fast --policy first_fit --measurement-seconds 600 --max-sim-time 10000 --output outputs/synthetic_30_run
```

用 YAML 时，先运行 `python -m pip install PyYAML`，然后用 `examples/synthetic_30.yaml` 替换第一条命令的配置文件。使用一个新的输出目录，生成器会保留已存在的目录。两份示例配置的参数相同。

| 配置项 | 含义 |
| --- | --- |
| `node_count` | 服务器总台数。 |
| `node_types` | 每组机器的机型 `model`、配比权重 `weight`、单机 GPU 卡数 `gpu_count`、单机 CPU 核数 `cpu_cores`。台数按权重分配并取整，总数等于 `node_count`。分不到机器的组不会产生任务。 |
| `gpu_load`、`cpu_load` | 正式到达任务的目标负载。各自等于请求资源量 × 服务秒数之和除以集群资源总量 × 测量窗口秒数。 `low` 为 0.80，`high` 为 1.04，也可直接填非负数字。任务请求按整卡、整核生成，实际生成值写在 `scenario.json` 中。 |
| `high_priority_fraction` | 正式到达任务中高优先级的比例，范围 0–1，默认 0.2。取整后，其余任务和初始任务为低优先级。 |
| `window_seconds`、`service_seconds` | 测量窗口和正式任务的服务时长，默认 600 秒和 60 秒。服务时长可填一个整数，或填范围 `[30, 90]`。最长时长必须小于测量窗口。 |
| `bursts` | 额外的任务突发波次，默认没有。每波填写开始秒数 `start_seconds`、到达时段长度 `duration_seconds`、权重 `weight`。时段长度为 0 表示同时到达。基线到达的权重固定为 1，基线与各波按权重分配总负载。各时段必须留出一个服务时长。 |
| `initial_gpu_occupancy` | 开局已占用 GPU 的比例，范围 0–1，默认 0.5。按每组机器的卡数取整。填 0 可从空集群开始。 |
| `initial_fragmentation` | 初始占用的分散程度，可填 `low`、`medium`、`high` 或 0–1 的数字，默认 `low`。在每组机器内，固定占用卡数，按此参数调整占用分布在多少台机器上。空集群或满集群的布局没有分散空间。 |
| `initial_service_seconds` | 开局任务的剩余时间，可填写一个整数或范围，例如 `[90, 180]`，默认沿用 `service_seconds` 的设置。 |
| `seed` | 随机种子，默认 42。固定它可复现任务规模、到达时刻和优先级分配。 |

GPU 任务只请求匹配机型的 GPU，CPU 任务只请求 CPU，便于单独调节两种负载。使用时长范围时，生成器按每个任务的实际卡秒或核秒分配负载。个别极小的机型或波次预算需要取整，实际负载见 `scenario.json`。开局任务另计，不改变正式任务的目标负载。修改测量窗口时，运行仿真的 `--measurement-seconds` 要改成对应秒数，`--max-sim-time` 可参考 `scenario.json` 的 `run` 字段。
