# 补丁说明：hetvllm-vllm-v0.29.0.patch

- **基线**：上游 vLLM `v0.29.0`，commit `98dff2a81d747d1dba01a47f939f48c3526d4206`
  （https://github.com/vllm-project/vllm）。
- **补丁**：`hetvllm-vllm-v0.29.0.patch`（`git diff --binary --full-index`，含运行时代码与回归测试，
  逐文件统计见 `DIFFSTAT.txt`）。
- **Runtime 来源**：MoLink Runtime 的 `refactor/trim-molink-runtime` 分支，commit `30d486dc2f6137d1cbc23cd115f92e673ab950bc`。
  补丁应用后的 Git tree 为 `6b3a63fe0b2dea190b25f57d71217d108a25bced`。
- 2026-11-15 的基础版本验证见
  [`dynamic-pp-release-0.29.0.json`](../data/validation/dynamic-pp-release-0.29.0.json)。
- 旧版链路功能的升级验证记录见
  [`../docs/UPGRADE-0.29.0.md`](../docs/UPGRADE-0.29.0.md)。
- 链路优化通过 `HETVLLM_*` 启用；动态 PP 通过 `VLLM_PP_RECONFIGURE_*`
  启用。`scripts/serve.sh` 设置动态 PP 所需的运行模式。

## 应用与安装

单机动态 PP 在本机安装；双机链路部署需要在 A、B 两台机器分别安装。

```bash
git clone https://github.com/vllm-project/vllm.git && cd vllm
git checkout 98dff2a81d747d1dba01a47f939f48c3526d4206          # v0.29.0
git apply --check /path/to/MoLink/patch/hetvllm-vllm-v0.29.0.patch
git apply /path/to/MoLink/patch/hetvllm-vllm-v0.29.0.patch
uv venv --python 3.12 && . .venv/bin/activate
uv pip install --python .venv/bin/python --no-deps -r requirements/runtime-cu129.txt
WHEEL=https://github.com/vllm-project/vllm/releases/download/v0.29.0/vllm-0.29.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl
VLLM_VERSION_OVERRIDE=0.29.0+molink.cu129 VLLM_USE_PRECOMPILED=1 \
    VLLM_PRECOMPILED_WHEEL_LOCATION="$WHEEL" \
    uv pip install --python .venv/bin/python --no-deps --no-build-isolation -e .
uv pip check --python .venv/bin/python
```

补丁包含 Python、JSON、启动脚本、固定依赖及运行文档；CUDA 内核使用
同版本预编译 wheel（`VLLM_USE_PRECOMPILED=1`）。
链路的边界张量要求 BF16；`kit/het.py` 显式传入 `--dtype bfloat16`。
使用与 0.29.0 wheel 匹配的 torch 2.13.0+cu129 和 Transformers 5；实际验证环境见升级记录。

## 动态 PP 运行

动态 PP 调度和标定面向本地 Llama-2-7B、PP2/TP1、BF16、V2 Model Runner、eager 与 Triton Attention。
包含异构 GPU Profiling、成本模型与切分选择、在线权重/KV 迁移、Layer Stacking、
非连续 Attention、Dirty Bitmap、增量 Patch、安全 Commit 和 Migration Admission Gate。
TEE 保留扩展接口。

完成上述安装后，在 vLLM 根目录启动：

```bash
MOLINK_MODE=manual CUDA_VISIBLE_DEVICES=0,1 bash scripts/serve.sh /path/to/llama \
  --max-model-len 512 --max-num-seqs 8 --max-num-batched-tokens 128 \
  --num-gpu-blocks-override 128 --gpu-memory-utilization 0.8
```

默认监听 `127.0.0.1:8000`。32 层模型可通过以下命令切换至 `18/14`：

```bash
.venv/bin/python -m vllm.distributed.pp_reconfigure monitor --samples 1
.venv/bin/python -m vllm.distributed.pp_reconfigure reconfigure --boundary 18
```

自动调度使用与模型、GPU 和 serving 配置匹配的 Schema 2 Profile。各部署模式与标定步骤见补丁内
`docs/design/pp_reconfiguration.md`，也可直接查看
[MoLink 运行指南](../docs/REPRODUCE.md#动态-pp单机双-gpu)。
运行产物默认写入被 Git 忽略的 `runtime/`。
服务启用开发控制接口，默认仅监听本机。

## 链路功能逐文件说明

| 文件 | 作用 | 对应技术 |
|---|---|---|
| `vllm/distributed/pp_link.py`（新增） | 跨机 PP 传输：用 ZMQ 替代 NCCL isend/irecv。消息按 32 KiB 分片；分 hi（解码）/lo（prefill）两档优先级，hi 可以插到在途 prefill 字节前面；每个方向有 ack 窗口做反压；元数据放在消息头里，省掉每步一次 gloo 对象往返；边界张量 int8/int4 分组对称量化；`HETVLLM_PP_MERGE=1` 时只传 s=h+r 一个向量（接收端伪造零残差，下一级融合 add+RMSNorm 精确算出 RMSNorm(s)）。收发全程异步（GPU 上拼好整块、一次非阻塞 D2H、发送线程等 CUDA event；步柄只等上一条消息交给 ZMQ，不等 ack；接收端零拷贝收帧、按 event 回收 pinned 缓冲）、启动时预分配 pinned 池、`HETVLLM_PP_LINK_FROM` 选择跨机那一跳（PP4）；接收端用模块级句柄（修掉每步一个局部类造成的显存泄漏）并分片反量化（EVALUATION §3.3） | 链路、编解码、边界合并 |
| `vllm/distributed/parallel_state.py` | `isend/irecv_tensor_dict` 在链路开启时改走 pp_link | 链路接入 |
| `vllm/v1/worker/gpu_worker.py` | 把调度器给的 hi/lo 类别传给链路（`set_step_hint`），其余是 PP 时间线 trace（读上一步 GPU 时间只查询、不阻塞）和 profiler 窗口（默认关） | 链路优先级 + 观测 |
| `vllm/v1/core/sched/scheduler.py` | TP-C 调度：`pred` 在线拟合完成时间 rt(rows)=base+slope·rows（衰减最小二乘），据此求 chunk 大小；有解码心跳（紧急时拆出 hi 微批先提交），平时合并大块，有防饿死、dip 硬帽、≤256 token 短提示词快车道；`auto`（v2）作热切换基线；TP-D 净感知 chunk 上限；`HETVLLM_SCHED_CTRL` 文件可在线改参数和 mode。`HETVLLM_TOK_TAIL=1` 时，对上一步没被调度的请求不再整份重发 prompt+输出 token 列表（V2 执行器不读，V1 只读输出尾部） | 预测式调度、控制面瘦身 |
| `vllm/v1/core/sched/output.py` | SchedulerOutput 增加 `pp_hi`、`het_t_sched`、`het_rows` 三个字段 | 调度 → 链路/RTT 反馈 |
| `vllm/model_executor/layers/fused_moe/configs/E=128,N=384,…RTX_3090.json`、`…RTX_4090.json` | 两种卡上针对 Qwen3-30B-A3B TP=2 形状调好的 fused-MoE 内核配置（内核级：4090 小 batch 2.3–3.8×、3090 大 batch 1.16–1.37×）。vLLM 按 GPU 型号自动加载，原生基线也会用到，所以不贡献我们对原生的倍率 | MoE 调参 |
| `vllm/entrypoints/openai/completion/serving.py` | 客户端断开后立即 abort 引擎请求（保留 MoLink 的断连清理） | SLO 回放正确性 |
| `vllm/v1/engine/core.py` | 启动时打一行实际执行配置（runner/async/batch_queue） | 观测 |
| `tests/v1/core/test_scheduler.py`、`test_async_scheduler.py`、`tests/v1/worker/test_gpu_worker.py` | 验证 TP-C 的共享 prefill 预算、V1/V2 token 负载以及发送句柄在下一步前被等待 | 升级回归测试 |

## 环境变量参考（不设 = 上游行为）

| 变量 | 默认 | 终版取值 | 含义 |
|---|---|---|---|
| `HETVLLM_PP_LINK` | 0 | 1 | 启用 pp_link |
| `HETVLLM_PP_LINK_BIND` / `_PEER` | 必填 | A 的 IP / B 的 IP | 链路两端地址（开启链路时必须设置） |
| `HETVLLM_PP_LINK_PORT` | 27100 | — | 起始端口（每条 lane/方向/优先级占一个） |
| `HETVLLM_PP_LINK_CODEC` | bf16 | int4 | 边界编解码：bf16 / int8（质量档）/ int4（吞吐档） |
| `HETVLLM_PP_LINK_INT4_GROUP` | 32 | — | int4 分组通道数 |
| `HETVLLM_PP_LINK_SLICE_KIB` | 32 | 32 | 分片大小（256 KiB 实测更差） |
| `HETVLLM_PP_LINK_WIN_MB` | 8 | 8 | 每方向未确认字节窗口 |
| `HETVLLM_PP_LINK_LANE_MBPS` | 0 | 0 | 每条 lane 限速（0 = 不限） |
| `HETVLLM_PP_MERGE` | 0 | 1 | 边界只传 s=h+r |
| `HETVLLM_PP_LINK_ASYNC` | 1 | 1 | 链路异步收发；0 = 同步路径（对照用，EVALUATION §5） |
| `HETVLLM_PP_LINK_POOL` | 8 | 8 | 每方向预分配的 pinned 缓冲个数（发送端 ×2） |
| `HETVLLM_PP_LINK_FROM` | 0 | PP2: 0；PP4: 1 | 跨机那一跳的发送级（A 上最后一级） |
| `HETVLLM_TOK_TAIL` | 0 | 1 | V1 只发输出 token 尾部；V2 已由上游省去 cached token 列表 |
| `VLLM_USE_V2_MODEL_RUNNER`（上游变量） | 默认 V2 | 1 | 强制 Model Runner V2（`--runner v2`）；原生基线也单独测了这一项 |
| `HETVLLM_TPC` | 未设 | 默认不开；`--best-tpc` 为 pred | 调度模式 auto / pred（可选，见 EVALUATION §3.6） |
| `HETVLLM_TPC_GATE_MS` | 95 | A3B 95；32B 400 | TP-C 每 token 预算（32B 光解码一步就约 100 ms，必须放宽） |
| 其余 `HETVLLM_TPC_*`：`_HI_ROWS` 256、`_SPLIT` 1、`_FASTLANE` 1、`_DIP_MS` 180、`_MIN_ROWS` 64、`_LO_STARVE_MS` 400、`_HI_T_MS` −60、`_ALPHA` 0.6、`_AROW_MS` 0.34、`_BROW_MS` 0.11、`_ROW_MS`（空 = 由带宽估计算）、`_EPS_MS` 0、`_STEPS_PER_TOK` 2 | 如左 | 默认 | TP-C 细项：hi 微批行数上限、紧急 decode 单独成批、短提示快车道、dip 硬帽、最小块、lo 饥饿上限、在线完成时间模型的初值与平滑系数（scheduler.py） |
| `HETVLLM_NET_BW_MBPS` / `_BYTES_PER_TOK` / `_TGT_MS` | 0 / 8192 / 150 | `--best`：0（关）；`--best-tpc`：26 / 1152 / 80 | 带宽和每 token 字节的估计值：pred 模式只用来算每行静态成本 row_ms（进而算 dip 硬帽）；非 pred 模式用于 TP-D chunk 上限 |
| `HETVLLM_SCHED_CTRL` | 未设 | 文件路径 | 在线可调的 JSON 控制文件 |
| `HETVLLM_PP_TRACE`、`HETVLLM_LINK_STATS`、`HETVLLM_PROF_STEPS` | 关 | — | 观测工具 |
| `HETVLLM_PROF_STEPS=ta:b` + `HETVLLM_PROF_CUDA_ONLY=1` | 关 | — | 空泡率测量：首个有效步后第 a–b 秒，只抓 GPU kernel；开窗前若空闲超过 5 秒则重新计时（EVALUATION §7） |

`kit/het.py start --best` 会把上表“终版取值”一次设齐（`--best-tpc` 再加 TP-C）。
