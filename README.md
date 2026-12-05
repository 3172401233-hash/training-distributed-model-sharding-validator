# Shard Recovery Planner

面向“模型参数 shard 从 64 调整到 80、旧 optimizer shard 与参数 shard 坐标系不一致”的恢复规划工具。它根据参数名、形状、旧/新 shard mapping、optimizer state、rank 和恢复事件，计算每个参数的合法加载、重分片、optimizer 迁移、不可迁移范围、重算范围和回滚计划。

## 安全边界

**本项目不加载真实模型，也不读取或解析真实 checkpoint 二进制、PyTorch 张量、optimizer 文件或 GPU 梯度。** 它只处理 JSON/dict 形式的坐标、分片元数据、校验和与事件日志，输出可审计的恢复计划。实际执行拷贝、加载和训练恢复时，仍应由可信运行时按照计划操作并再次校验 checksum、coverage 和梯度路由。

实现仅使用 Python 标准库，语法和类型注解按 Python 3.8.2 兼容编写；在 Python 3.8+ 上可直接运行。

## 快速验证

```bash
python3 -m unittest discover -s tests -v
python3 -m compileall -q shard_recovery tests
```

同一套测试已在 Python 3.14 和 Python 3.8 系列解释器（3.8.20）上通过；代码不使用 Python 3.9+ 专属语法或标准库 API。

运行示例：

```bash
# 64 -> 80，包含旧 optimizer 物理坐标偏移和 shard 编号置换
python3 -m shard_recovery.cli \
  --input examples/minimal_64_to_80.json \
  --output /tmp/minimal-plan.json

# 错误梯度路由 + 回滚事件场景
python3 -m shard_recovery.cli \
  --input examples/incident_rollback.json \
  --output /tmp/rollback-plan.json
```

CLI 默认即使计划包含 blocking issue 也返回 0，因为计划本身是结果；加 `--fail-on-blocking` 后，存在 `blocking_issues` 时返回 1，适合 CI。输入文件路径也可以写成 `-` 从 stdin 读取，`--rank all` 可覆盖请求中的 rank 并生成全局计划。

## Python API

```python
from shard_recovery import build_recovery_plan

request = {
    "rank": 0,
    "parameters": [{"name": "layer.weight", "shape": [1280]}],
    "old_mapping": {"shard_count": 64, "assignments": [...]},
    "new_mapping": {"shard_count": 80, "assignments": [...]},
    "optimizer_state": [...],
    "recovery_events": [...],
}

plan = build_recovery_plan(request)          # 使用 request["rank"]
rank_zero_plan = build_recovery_plan(request, rank=0)
global_plan = build_recovery_plan(request, rank="all")
```

返回值是普通 dict，可直接 `json.dumps(...)`。CLI 的 `--output` 就是该对象。

## 输入契约

所有坐标均按参数 flatten 后的**半开区间** `[start, end)` 解释，`numel = prod(shape)`。

### 顶层字段

- `rank`：当前 rank，整数或 `"all"`。未提供时按 `"all"` 规划。
- `parameters`：参数列表，每项包含：
  - `name`：参数名。
  - `shape`：正整数维度列表，例如 `[1280]` 或 `[4096, 4096]`。
  - 可选 `dtype`，仅用于记录。
- `old_mapping` / `new_mapping`：旧 64-shard 和新 80-shard 参数坐标映射；也接受 `old_parameter_mapping`、`new_parameter_mapping` 等别名。
- `optimizer_state`：旧 optimizer 状态切片列表。也可以用 `old_optimizer_mapping` 提供带 `state_key` 的 mapping。
- `available_shards`：按 artifact 给出当前可读 shard 白名单：
  `old_parameter`、`new_parameter`、`old_optimizer`、`new_optimizer`。未提供的 artifact 默认不按白名单限制。
- `missing_shards`：显式缺片列表，例如 `[{"artifact": "old_optimizer", "shard": 3}]`。
- `shard_owners`：shard 到 rank 的映射；assignment 内的 `rank` 优先级更高。没有归属信息时，rank `r` 默认拥有 `shard == r` 的新分片。
- `expected_versions`：可选版本约束，例如 `{"old_mapping": "parameter-64", "new_mapping": "parameter-80", "optimizer_state": "optimizer-64"}`。
- `recovery_events`：按时间或 `seq` 排列的恢复事件。

### Mapping assignment

```json
{
  "parameter": "model.layers.0.weight",
  "shard": 7,
  "rank": 0,
  "param_range": [1024, 2048],
  "shard_range": [64, 1664],
  "state_key": "exp_avg",
  "checksum": "optional-content-checksum",
  "version": "optimizer-64"
}
```

字段别名包括 `param_start/param_end`、`param_offset/param_length`、`shard_start/shard_end`、`shard_offset/shard_length`。

关键约束：

- `param_range` 是参数逻辑坐标系，是跨 64→80 重分片和 optimizer 迁移的唯一权威坐标。
- `shard_range` 是该切片在所属 shard buffer 中的物理坐标。
- 旧 optimizer shard 编号、偏移和排列可能与旧参数 shard 不同；规划器不会用“相同 shard id”直接拷贝，而是执行
  `逻辑参数区间 → 旧 optimizer 物理区间 → 新参数/optimizer 目标物理区间` 的仿射翻译。
- 同一 `(parameter, state_key)` 内的区间用于覆盖和重叠分析；`exp_avg` 与 `exp_avg_sq` 是独立状态命名空间，互不构成重叠。

### 恢复事件

支持的事件类型（大小写、空格、连字符不敏感）包括：

- `checkpoint_saved`：带 `checkpoint`、`step`。
- `load_started`、`shard_loaded`、`load_succeeded`。
- `shard_missing`、`load_failed`。
- `training_started`、`training_stopped`。
- `gradient_written` / `gradient_applied`：可带 `parameter`、`step`、canonical `range`，或物理 `shard/shard_offset/length`。
- `optimizer_step`。
- `rollback_requested`、`rollback_completed`。

事件中的 `shard_missing` 会更新可用性；`gradient_written` 会用新 mapping 把物理写入路由回逻辑参数，识别写错参数、越界和不可路由位置。

## 输出结构

顶层关键字段：

- `status`：`ready`、`blocked`、`recovery_with_recompute` 或 `rollback_required`。
- `safe_to_start_training`：当前计划是否没有 blocking issue、未完成回滚和待执行重算。
- `mapping_validation`：三个 mapping 的区间、覆盖、重叠、缺片和 issue 报告。
- `parameters[]`：每个参数的 rank 专属计划。
- `unmigratable_parameters[]`：不能自动迁移的参数、原因、坐标范围和恢复策略。
- `recompute_scope`：需要重置/重放的 optimizer 区间、梯度事件和训练 step。
- `recovery`：事件分析、错误梯度写入和受污染 step。
- `rollback`：回滚目标、丢弃 step 和有序动作。
- `issues` / `blocking_issues`：稳定错误码和消息。
- `summary` 与 `next_actions`：计数、缺片、重叠和建议执行顺序。

单个参数的状态包括：

- `not_owned_by_rank`：该 rank 不拥有任何新 mapping 目标分片。
- `migration_plan_ready`：参数和/或 optimizer 切片已有可执行迁移动作。
- `ready`：没有需要迁移的状态，且加载坐标合法。
- `optimizer_recompute_required`：参数权重可合法加载，但部分 optimizer 切片缺失、冲突或版本不一致。
- `blocked_parameter_load`：参数权重本身存在无法安全加载的区间。

迁移动作状态包括 `planned`、`duplicate_selected`、`source_unavailable`、`blocked_overlap`、`blocked_version`、`missing_coverage`。

## 判定规则

- **形状与边界**：校验 shape、负区间、空区间、`param_end > numel`、shard id 越界以及逻辑/物理长度不一致。
- **缺失覆盖/缺片**：用半开区间并集求补集；mapping 未覆盖的坐标进入 `missing_ranges`。显式缺片或 `shard_missing` 事件使相关动作变为 `source_unavailable`。
- **重叠 shard**：
  - 所有重叠副本 checksum 一致且版本一致时，标记 `SHARD_OVERLAP_DUPLICATE`，按 `(shard, start, end, ...)` 确定性选择一个源。
  - checksum 缺失、不同或版本混合时，标记 `SHARD_OVERLAP_CONFLICT`，把重叠段排除出自动迁移并加入不可迁移/重算范围。
- **版本不一致**：`expected_versions` 不匹配、同一 mapping 内 fragment 版本混合、fragment 与 mapping 版本不一致，或加载事件版本与计划版本不一致时，阻断相关源切片。
- **Rank 隔离**：只对请求 rank 拥有的新分片生成本地动作；全局 `rank="all"` 会规划全部 80 个目标 shard。
- **回滚**：若出现错误梯度路由、越界写入、blocking issue 后已开始训练，或收到 `rollback_requested`，生成回滚动作；`rollback_completed` 后仍保留安全点之后 step 的重算范围。

## 测试覆盖

`tests/test_shard_recovery.py` 使用纯内存夹具和 CLI 子进程覆盖：

- 64→80：1280 个元素按旧 64×20、新 80×16 切分；校验全部目标覆盖、边界交叉切片、optimizer shard 置换和物理偏移翻译。
- rank 0：只生成新 shard 0 的动作，并验证不拥有 `shard 79` 的 bias。
- 缺 optimizer shard、缺参数 shard、`shard_missing` 事件三条路径。
- 冲突重叠与同 checksum 重复重叠。
- optimizer 版本不一致阻断。
- 错误梯度物理路由、越界梯度、已完成/未完成回滚和 step 重算。
- CLI JSON 输出与 `--fail-on-blocking` 退出码。

## 代码结构

- `shard_recovery/geometry.py`：区间相交、合并、补集和断点分区。
- `shard_recovery/model.py`：数据结构、状态和稳定 issue code。
- `shard_recovery/mapping.py`：mapping 解析、校验、覆盖/重叠分析、目标分区和物理写入路由。
- `shard_recovery/events.py`：事件归一化、可用性更新、梯度检查和回滚计划。
- `shard_recovery/planner.py`：主规划器与 `build_recovery_plan` API。
- `shard_recovery/cli.py` / `shard_recovery/__main__.py`：命令行入口。
- `tests/test_shard_recovery.py`：unittest 回归测试。
- `examples/`：可直接运行的最小 64→80 和回滚示例。

## 后续接入真实恢复运行时

本仓库只产出安全计划。接入真实训练框架时，应把每个 `RESHARD_PARAMETER_SLICE` 和 `MIGRATE_OPTIMIZER_STATE` 动作交给受信 loader：按 `source.shard_range` 读取、按 `target.shard_range` 写入、执行 checksum 校验、覆盖完整性检查和小规模梯度路由冒烟测试；任何 `blocking_issues` 未清零前不应开始训练。
