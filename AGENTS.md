# AGENTS.md — `metaops` Agent Guide

本文件面向开发、验证及撰写评测报告的 AI Agent，规范 `metaops` 的 Zero-GPU 仿真运行、与 `exec_diff` 的对称 A/B 白盒对比评估、大规模与存储发压验证，以及自动化 Perfetto 截图流程。

## 1. 核心定位与分层协作

- **`metaops`**：底层 C `LD_PRELOAD` CUDA 拦截器（`libmetaops_cuda.so`）+ 上层非原生算子 Meta 化与校准引擎，在纯 CPU 节点以零显存运行未修改 AI 框架（PyTorch / Megatron / Miles / SGLang / vLLM / GPUDirect KV）。
- **[`cklxx/exec_diff`](https://github.com/cklxx/exec_diff)**：独立对称 A/B 执行过程白盒对比工具，对同一 workload 下 A/B 两组（各 $N \ge 2$ 次完整执行，`a_0..N-1` 与 `b_0..N-1`）采集的 `callwatch` + `nsys` 轨迹先做双星型线程匹配与共享整行一对一执行指派，再输出三项 `[0, 1]` 距离指标（`callwatch_stack_distance`、`callwatch_call_order_distance`、`nsys_structure_distance`，每项均给出 A 组内、B 组内与 A/B 跨组均值）与 Perfetto 双轨对比 Trace。

## 2. 一键采集与对称评估（`metaops` → `exec_diff`）

使用内置桥接模块自动完成 $N \ge 2$ 组 A 组（真卡 CUPTI）与 B 组（Zero-GPU NVTX）采集、目录打包、Markdown 报告与 Perfetto 导出：

```bash
python -m metaops.exec_diff_bridge /path/to/user_app/workload.py \
  -o ./eval_bundle \
  --runs 2 \
  --gpu-id 0 \
  --gpu-profile h20 \
  --title "ExecDiff: Real H20 vs Zero-GPU" \
  --zoom-start 1000 --zoom-count 140
```

仅采集（在另一环境评估）可加 `--capture-only`，随后直接运行：

```bash
exec-diff from-dir ./eval_bundle --format markdown --output ./eval_bundle/report.md
```

### 采集必须遵守的四条铁律

1. **`LD_PRELOAD` 置于 `nsys` 之后**：`nsys profile -t nvtx ... env LD_PRELOAD=/path/to/libmetaops_cuda.so ... python ...`。严禁放在 `nsys` 之前，否则 `nsys` 进程自身会被拦截报错。
2. **真卡组必须加 `-t cuda,nvtx,cublas,cudnn`**：确保 cuBLAS/cuDNN 内部子调用打上 NVTX 区间，使 `exec_diff` 的 `canonical_cuda` 模式精确对齐 PyTorch 直接调用。
3. **`callwatch --allowed-dirs` 严格隔离业务目录并开启 `--no-dedupe`**：被测脚本必须位于独立目录，`--allowed-dirs` 禁止覆盖 `metaops/src`（`exec_diff_bridge` 内置校验会自动拦截违规路径）。
4. **控制面与 NVTX 开关**：Zero-GPU 采集必须开启 `METAOPS_CUDA_NVTX=1` 与 `METAOPS_CUDA_CONTROL_PLANE_CPU=1`。

## 3. 大规模与存储发压关键环境变量

| 变量 | 默认值 | 用途 |
| --- | --- | --- |
| `METAOPS_CUDA_PROFILE` | `h20` | 目标 GPU 硬件档案（`h20`/`h100`/`h200`/`b200`/`a100`） |
| `METAOPS_CUDA_NUM_GPUS` | `8` | 模拟可见 GPU 数量 |
| `METAOPS_CUDA_SMALL_BACK_LIMIT` | `4194304` (4 MiB) | 真实 RAM 支撑阈值，超出走 `MAP_NORESERVE` 零 RSS |
| `METAOPS_CUDA_CONTROL_PLANE_CPU` | `1` | 启用小张量控制面真实计算 |
| `METAOPS_CUDA_NVTX` | `0` | 设为 `1` 向 `nsys -t nvtx` 注入标准 CUDA Runtime API 区间 |
| `METAOPS_CUDA_TRACE_LOG` | 空 | 输出原生 `.jsonl` CUDA API 轨迹（`exec_diff` 可直接读取） |
| `METAOPS_NCCL_TCP` | `0` | 设为 `1` 启用跨节点星型 TCP NCCL 代理（纯 CPU 多机） |
| `METAOPS_CUDA_PACED` | `0` | 设为 `1` 按校准 GPU 耗时真实休眠，用于存储节拍发压 |

## 4. 自动化 Perfetto 截图与出图规范

Agent 为评测文档或 Issue 生成真实的 `ui.perfetto.dev` 双轨对比截图时：

1. **生成双轨 `.json.gz`**（`exec_diff_bridge` 已自动生成 `perfetto_full.json.gz` 与 `perfetto_zoom.json.gz`，也可手动调用）：
   ```bash
   exec-diff perfetto eval_bundle/a_0.nsys-rep eval_bundle/b_0.nsys-rep \
     -o eval_bundle/perfetto_full.json.gz
   exec-diff perfetto eval_bundle/a_0.nsys-rep eval_bundle/b_0.nsys-rep \
     -o eval_bundle/perfetto_zoom.json.gz --zoom-start 1000 --zoom-count 140
   ```
2. **用真实浏览器渲染并截 Retina 图（2x DPR，`1440×900`）**：
   - 交互式浏览器 Agent（如 `ego-browser`）：打开 `https://ui.perfetto.dev` → 点击 `Open trace file` 导入 `.json.gz` → 展开 A/B 两条进程轨道 → 按键盘 `f` 键全屏对齐 → 截图保存。
3. **证据一致性**：图注中的事件总数、时间跨度、匹配线程列数（`K`）与 A 组内 / B 组内 / A-B 跨组三列得分必须与同批次 `report.md` / `report.json` 严格一致。

## 5. 开发与提交约束

- **本地必跑测试**：
  ```bash
  PYTHONPATH=src pytest -v tests/
  ruff check src tests
  ```
- **术语规范**：统一使用 `Zero-GPU` / `纯 CPU 节点`（不用“无卡”）与 `调用栈`（不用“堆栈”）。
- **文档风格**：低信息密度、高认知密度，短句明确因果，表格每格仅放 1 个核心信息。
- **公开仓库卫生**：严禁在代码、测试或文档中写入内部链接、内部域名或企业邮箱。
