# 复现指南

本文说明怎么在你自己的两台机器上复现 README 里的结果。**主线是 PP2**（两级流水线，每台机器一张卡，Qwen3-8B）；
PP2×TP2（A3B、32B）和 PP4 是次要拓扑，用同一套脚本，只是启动参数不同（第 3 节）。所有命令都在 A 机执行；B 机只需装好环境，
由脚本经 ssh 远程驱动。不想跑集群、只想核对数字，直接看第 7 节。

各部分的耗时（不含模型冷加载）：

| 内容 | 对应 README | 耗时 |
|---|---|---|
| 冒烟测试（第 4 节） | — | 约 5 分钟 |
| **PP2 消融：12 项吞吐 + 过载实验，10 个配置**（第 5 节） | §3.1、§3.2、§3.6 | 约 3.5 小时 |
| PP2 空泡率（第 6 节） | §3.4 | 每个窗口的耗时我们没有单独计时；每个窗口含一次引擎启动 |
| PP2 精度（第 6 节） | §3.7 | 每个配置约 10–12 分钟（含引擎启动），共 5 个 |
| A3B / 32B 的 40 项配对测试（`bench.sh`） | §5 | A3B 约 2 小时，32B 更久 |
| PP4 | §7 | 与消融同一脚本，每个配置的耗时与 A3B 相近，我们没有单独计时 |

## 0. 硬件与软件（我们的测试环境）

| | A（stage 0） | B（stage 1） |
|---|---|---|
| GPU | 2× RTX 4090 24GB（驱动 570.211.01） | 2× RTX 3090 24GB（驱动 570.195.03） |
| GPU 互联 | 无 P2P（全走 PYNCCL） | 无 P2P（经根复合体） |
| 机间链路 | 1 GbE 直连（约 940 Mbps），用 tc 限速到 100/250/500/1000 Mbps | 同左 |
| 系统 | Ubuntu 22.04.5，Python 3.12.13，torch 2.11.0+cu129，ray 2.59.0，pyzmq 27.2.0 | 同左 |

其他硬件也能跑。倍率依赖两台机器的算力比和链路带宽，第 4 节的数字只对上述环境成立。

## 1. 安装（两台机器都要做）

```bash
git clone https://github.com/vllm-project/vllm.git && cd vllm
git checkout 0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665          # v0.23.0
git apply /path/to/patch/hetvllm-vllm-v0.23.0.patch
uv venv --python 3.12 && . .venv/bin/activate
VLLM_USE_PRECOMPILED=1 uv pip install -e . --torch-backend=auto
uv pip install pyzmq aiohttp matplotlib
```

模型（BF16）：`Qwen/Qwen3-8B`（PP2 主线，README §3）；次要拓扑用 `Qwen/Qwen3-30B-A3B`（README §5.1、§7）和 `Qwen/Qwen3-32B`（README §5.3）。**两台机器上的绝对路径必须相同**
（ray 的 worker 按同一路径加载权重）。

另需：
- A → B 免密 ssh（密钥）。
- 两台机器都能执行 `tc`：A 以 root 运行，或设 `A_SUDO="sudo -n"`；B 设 `B_SUDO`。
- A 上放行端口 26000（API）、6399（ray）、27100–27120（pp_link）。

## 2. 配置

```bash
cd kit
cp cluster.env.example cluster.env      # 填 IP、网卡、GPU、venv、模型路径
set -a; . ./cluster.env; set +a
```

**PP2 主线（每台机器一张卡）**要在 `cluster.env` 里设：`GPUS_A` 只写一张 4090，`B_NUM_GPUS=1`。后一项必须设：
否则 Ray 会把两级都放到空卡更多的 B 上，数据根本不跨机（用 `B_NUM_GPUS` 限制 Ray 的资源，**不要**用
`CUDA_VISIBLE_DEVICES` 限制 B，V2 执行器会报 `invalid device ordinal`）。PP2×TP2 用 `GPUS_A` 两张卡、不设 `B_NUM_GPUS`。

## 3. 各拓扑的启动参数

`het.py start` 的 `--best` 把终版配置一次设齐（`--link --codec int4 --merge --net-bw 0 --runner v2 --tok-tail`）；
不带任何参数就是原生 vLLM（所有 `HETVLLM_*` 开关关闭）。

| 拓扑 | 模型 | `het.py start` 参数 | 默认切分（A / B） | 对应 README |
|---|---|---|---|---|
| **PP2（主线）** | Qwen3-8B | `--model q8 --tp 1 --best` | 20 / 16 | §3 |
| PP2×TP2 | Qwen3-30B-A3B | `--best` | 28 / 20 | §5.1 |
| PP2×TP2 | Qwen3-32B | `--best --model d32` | 32 / 32 | §5.3 |
| PP4 | Qwen3-30B-A3B | `--best --tp 1 --pp 4`（`GPUS_A` 两张卡） | 14 / 14 / 10 / 10 | §7 |

- 原生基线：同样的 `--model`、`--tp`、`--pp`，不加 `--best`。稠密模型（8B、32B）原生默认就是 V2 执行器；A3B 默认 V1，
  所以 A3B 和 PP4 另测一次 `--runner v2` 的原生。
- `--best-tpc`：在 `--best` 上加 TP-C 调度，换逐 token 时延，吞吐约降 20–25%（README §4.6）。
- 切分用 `--partition A,B` 改；PP2 的 8B 在 250 / 1000 Mbps 下 `--partition 24,12` 的空泡率更低（README §3.5）。
- 每次换系统前必须 `het.py stop`，确认 `pgrep -f EngineCore` 为空、GPU 显存已释放，再 `up` + `start`；`bench.sh`、`ablate.sh`、
  `bubble.sh` 都已经这样做了。

## 4. 冒烟测试（约 5 分钟，冷加载时更久）

```bash
python het.py up                         # ray：A 作 head，B 加入
python het.py start --model q8 --tp 1 --best && python het.py wait
python het.py tc set 250                 # 必须打印 "verified"
python greedy.py --tag ours              # 写 $HET_RESULTS/ours_gen_fixed.json
python replay.py replay --trace dec_sat --rate 16 --dur 45 \
    --out $HET_RESULTS/runs/smoke.json   # 预期 done=16
python het.py stop && python het.py tc clear
```

`$HET_RESULTS/engine.log` 里应能看到一行 `hetvllm exec config: runner=V2 async_scheduling=True batch_queue_size=3
pp_size=2 tp_size=1`（`--best` 强制 Model Runner V2；PP2×TP2 的 A3B 原生默认是 `runner=V1 ... batch_queue_size=2`）。

## 5. PP2 主线：12 项吞吐、过载实验与消融（README §3.1、§3.2、§3.6，约 3.5 小时）

`kit/ablate.sh` 对清单里的每个配置：清场 → 重建 ray → 启动新引擎（自动加 `--no-prefix-cache`；20 秒内就“健康”判为僵尸引擎并中止）→
greedy 捕获 → 在 100 / 250 / 1000 Mbps 各跑 decode M=4、decode M=32、prefill 48×8K、混合负载 → 250 Mbps 过载实验（300 秒，
0.5 个/秒）。汇总用 `kit/ablate_tab.py`（每项倍率的几何均值 + 过载达标数）。

```bash
cd kit
cat > cfg.txt <<'X'
nat2c    --model q8 --tp 1
natv1    --model q8 --tp 1 --runner v1
nat2t    --model q8 --tp 1 --tok-tail
L2t      --model q8 --tp 1 --link --codec bf16 --net-bw 0 --runner v2 --tok-tail
LM2t     --model q8 --tp 1 --link --codec bf16 --merge --net-bw 0 --runner v2 --tok-tail
LQ2t     --model q8 --tp 1 --link --codec int4 --net-bw 0 --runner v2 --tok-tail
LQM2t    --model q8 --tp 1 --best
LQM2ts   --model q8 --tp 1 --best --link-sync
LQM2nt   --model q8 --tp 1 --link --codec int4 --merge --net-bw 0 --runner v2
full2t   --model q8 --tp 1 --best-tpc
X
bash ablate.sh cfg.txt ab                # 每个配置约 20 分钟（含引擎启动）
python ablate_tab.py --pfx ab --base nat2c --tags natv1,nat2t,L2t,LM2t,LQ2t,LQM2t,LQM2ts,LQM2nt,full2t
```

`cfg.txt` 里每一行是 README §3.6 表里的一行：`nat2c` = 原生默认（基线，V2），`natv1` = 原生强制 V1，`nat2t` = 原生 V2 +
tok-tail，`L2t` = + pp_link（bf16，两个向量），`LM2t` = + 合并（bf16），`LQ2t` = + int4（不合并），`LQM2t` = `--best`，
`LQM2ts` = `--best` 同步链路，`LQM2nt` = `--best` 不加 tok-tail，`full2t` = `--best-tpc`。8B 是稠密模型，没有“去掉 MoE 调参”的配置。
想只测主线 `--best` 对原生，留 `nat2c` 和 `LQM2t` 两行就够（约 40 分钟）。

**参考结果与建议判定**（README §3.6，12 项几何均值，对原生默认；`data/q8_pp2_ablation.csv`）：

| 配置 | 我们的结果 | 建议判定 |
|---|---|---|
| `--best`（`LQM2t`） | 1.91×（100 / 250 / 1000 Mbps：3.38 / 1.85 / 1.12）；§3.1 另一次测量 1.97× | ≥ 1.6× |
| `LQ2t`（只加 int4） / `LM2t`（只加合并） | 1.67× / 1.37× | 都低于 `--best` |
| `L2t`（只换传输层） | 1.01× | 0.9–1.15× |
| `natv1`（原生强制 V1） | 0.85× | < 1.0× |
| 过载实验达标数：`--best` / `--best-tpc` / 原生 | 106 / 138 / 0（共 155） | `--best` ≥ 90；`--best-tpc` ≥ 130；原生远低于 `--best` |
| 过载实验首 token 中位数：`--best` / 原生 | 1.6 s / 134.7 s | 相差一个数量级以上 |

每个配置只测了一次，各行依次运行；`--best` 的 12 项几何均值在两次测量间相差 3%，`--best-tpc` 的过载达标数在三次测量间在 138–151 之间，
判定留了余量。

PP2×TP2（A3B）和 PP4 的 12 项用同一个脚本：A3B 去掉 `--model q8 --tp 1`；PP4 在每行加 `--tp 1 --pp 4`（`GPUS_A` 给两张卡，
`B_NUM_GPUS` 不设）。参考：A3B 12 项对原生默认 2.28×（README §5.1 引用的是 40 项的 1.91×）；PP4 对原生 PP4 的 V1 / V2：2.53× / 1.90×
（`r7_o4f`，README §7）。

用我们的原始数据复算 README §3.6 的表（不需要集群）：

```bash
python ablate_tab.py --runs ../data/round6 --base q9a:nat2c \
  --tags q9a:natv1,q9a:nat2t,q9a:L2t,q9a:LM2t,q10a:LQ2t,q10a:LQM2t,q10a:LQM2ts,q10a:LQM2nt,q10a:full2t
```

（`q9a:` 是不经过量化器的配置，`q10a:` 是含 int4 的配置，两批在同一天不同时段运行。）

## 6. PP2 的空泡率与精度

### 6a. 空泡率（README §3.4）

`kit/bubble.sh TAG 带宽 [start 参数]`：每个窗口一个新引擎，profiler 只记 GPU kernel，跑完后收集两台机器的 trace，并用
`bubble.py --clip 2:32` 分析（只统计窗口里稳定的第 2–32 秒）；按 NCCL 种类拆分用 `nccl_split.py`。PP2 用 3 份混合负载（`MIX_X=3`，
216 个请求），否则“我们”做得太快，30 秒窗口的后半段会落在收尾阶段：

```bash
export MIX_X=3
bash bubble.sh native_250 250 --model q8 --tp 1                               # 原生默认（V2）
bash bubble.sh nativev1_250 250 --model q8 --tp 1 --runner v1                 # 原生强制 V1
bash bubble.sh ours_250 250 --model q8 --tp 1 --best                          # 我们，20/16
bash bubble.sh ours24_250 250 --model q8 --tp 1 --best --partition 24,12      # 我们，24/12
# 100 / 1000 Mbps：把 250 换掉；每个窗口都要重启引擎
```

两个检查：回放的 `wall` 应超过约 60 秒（否则窗口没填满）；引擎从启动到健康应超过 20 秒。

参考（250 Mbps，A / B，README §3.4，`data/q8_pp2_bubble.csv`）：原生默认 89.2% / 80.6%；我们 20/16 为 50.9% / 17.8%，24/12 为
40.8% / 38.6%。判定：24/12 下两段都相对原生默认降低 ≥ 50%（我们 54% / 52%）。注意：原生只测了 20/16 切分，且原生与“我们”不在同一时段
（README §3.4 的限制）。PP2 的原生默认在 1000 Mbps 的窗口里，我们遇到过一次 B 端 worker 无报错退出，重跑成功（README §3.4）；遇到就重跑该窗口。

PP2×TP2 的 A3B 同样用 `bubble.sh`，不加 `MIX_X`、不加 `--model`（README §5.2：原生默认约 94% / 90%，我们 `--best-tpc` 约 58% / 56%）。A3B 的原生 V2 在 1000 Mbps 开 profiler 时两次都卡死（上游行为，README §5.2），那一档只和原生默认比。

### 6b. 精度（README §3.7）

```bash
HF_ENDPOINT=https://huggingface.co bash get_datasets.sh   # 或换成镜像，如 https://hf-mirror.com
for cfg in "nat:--model q8 --tp 1" \
           "m4:--model q8 --tp 1 --best" \
           "m8:--model q8 --tp 1 --link --codec int8 --merge --net-bw 0 --runner v2 --tok-tail" \
           "m16:--model q8 --tp 1 --link --codec bf16 --merge --net-bw 0 --runner v2 --tok-tail" \
           "nat2:--model q8 --tp 1"; do
  tag=${cfg%%:*}; flags=${cfg#*:}
  python het.py stop; python het.py up; python het.py start $flags && python het.py wait
  python het.py tc clear                       # 精度与带宽无关，不限速
  python qeval.py --tag $tag
done
python het.py stop
python qeval_cmp.py nat nat2 m16 m8 m4 --csv $HET_RESULTS/qeval/summary.csv
```

`nat2` 是第二次原生运行，用来测批处理顺序带来的不确定性（噪声基线）。参考结果见 README §3.7（`data/q8_pp2_quant_accuracy.csv`，
我们的 tag 是 `q9nat` / `q9nat2` / `q9m16` / `q10m8` / `q10m4`）。建议判定：
- WikiText-2 困惑度：各配置相对原生都在 ±0.3% 以内（我们：−0.02% 到 0%）。
- merged bf16、merged int8、merged int4：MMLU / ARC / GSM8K 的配对 McNemar p > 0.05（我们 MMLU p：1.0 / 0.92 / 0.87）；
  bf16 / int8 与原生的一致率不低于原生重跑减 0.5 个百分点，int4 的一致率会更低（我们 MMLU 96.9%、GSM8K 94.2%）。
- merged int4：MMLU、ARC、GSM8K 变化都在 ±1 个百分点以内（我们 +0.03、−0.17、+0.38）。

## 7. 次要拓扑的配对测试与只看数据

### 7a. A3B、32B 的 40 项配对（README §5，开前缀缓存）

```bash
bash bench.sh a3b 2>&1 | tee $HET_RESULTS/bench_a3b.log
# 32B：bash bench.sh d32（两边分区都是 32/32；稠密 Qwen3 原生默认就是 V2，不另测 V2）
```

脚本依次跑原生（vLLM 默认执行器）、原生强制 V2（`--runner v2`，只对 A3B；`NATIVE_V2=0` 跳过）、ours（`--best`），每个系统：清场 →
重建 ray → 启动引擎 → 等健康（20 秒内“健康”判为僵尸引擎并中止）→ tc 限速并核对 → greedy 捕获 → 在 100 / 250 / 500 / 1000 Mbps 各跑 10 项
（decode M=1 / 4 / 16 / 32，M=16 配 256 / 4K 输入，prefill 48×2K / 4K / 8K，混合负载）→ 250 Mbps 过载实验。最后用 `accept_tab.py` 打印对照表。

**参考结果（A3B，`data/a3b_cells.csv`、`data/a3b_vs_native_v2_cells.csv`）与建议判定（对原生默认）：**

| 指标 | 对原生默认（V1） | 对原生 V2 | 建议判定 |
|---|---|---|---|
| 100 Mbps 档 prefill 48×8K | 6.29× | 5.63× | ≥ 5.0× |
| 100 Mbps 档混合负载 | 4.45× | 4.10× | ≥ 3.5× |
| 100 Mbps 档 10 项几何均值 | 2.93× | 2.81× | ≥ 2.4× |
| ≤250 Mbps 20 项几何均值 | 2.43× | 2.10× | ≥ 2.0× |
| 40 项几何均值 | 1.91× | 1.54× | ≥ 1.6× |
| 1000 Mbps 档几何均值 | 1.42× | 1.08× | ≥ 1.2× |
| 过载达标（ours / native） | 153 / 0 | 153 / 6 | ours ≥ 140 且原生远低于 ours |
| 跨机字节/token 比 | 0.14× | | ≤ 0.25× |

32B（`data/d32_cells.csv`）：40 项 1.25×、≤250 Mbps 1.42×、100 Mbps 1.67×；过载实验两边都是 0/155（超出硬件能力），只比原始产出（1.54×）。
40 项配对每个模型只跑了一次；关闭前缀缓存的 12 项（第 5 节）是另一时段的独立运行，与 40 项在共同测试项上的结论一致（README §2.5）。

### 7b. 只看数据、不跑集群

```bash
python make_arch.py                    # 重新生成 figs/fig01_architecture.svg
python make_figs.py                    # 由 data/ 重新生成 fig02–15 与 data/*.csv（需要 matplotlib；--only pp2 只出 fig02–06）
mkdir -p /tmp/acc/runs && cp data/raw/* /tmp/acc/runs/
HET_RESULTS=/tmp/acc python kit/accept_tab.py fin6_o fin6_n    # A3B 对原生默认
HET_RESULTS=/tmp/acc python kit/accept_tab.py fin6_o fin6_n2   # A3B 对原生 V2
HET_RESULTS=/tmp/acc python kit/accept_tab.py d9_o d9_n        # 32B
QEVAL_DIR=data/qeval python kit/qeval_cmp.py q9nat q9nat2 q9m16 q10m8 q10m4   # PP2 精度
```

原始文件命名为 `{tag}_{cell}_{band}.json`，每项还有一个 `.reqs.json`（逐请求记录：TTFT、ITL、TPOT、token 数）。`done` 字段统计的是生成长度达到
out_len 的请求数：在 1 Gbps 下，流式输出偶尔只收到 1023/1024 个 token，此时 `done=0`，但 `good_frac=1.0`，不影响吞吐口径。

| 位置 | tag | 内容 |
|---|---|---|
| `data/raw/` | `fin6_o` / `fin6_n` / `fin6_n2` | A3B 40 项：我们 / 原生默认 / 原生 V2（2026-10-30 23:27 → 10-31 01:35） |
| `data/raw/` | `d9_o` / `d9_n` | 32B 40 项：我们 / 原生（10-31 09:40 → 13:40） |
| `data/round6/` | `q8_*` | PP2（8B）：`n8` 原生默认、`n8v1` 原生 V1、`o8` `--best`、`o8b` `--best-tpc`（§3.1、§3.2） |
| `data/round6/` | `q9a_*`、`q10a_*` | PP2（8B）消融各配置（§3.6） |
| `data/round6/` | `r6_*` | A3B 的 12 项：`LQM2t` = `--best`，`full2t` = `--best-tpc`，`nat2c` = 原生 V2，`natv1` = 原生默认 |
| `data/round6/` | `p4_*`、`r7_o4f` | PP4（§7）；`r7_LQM2tb4`、`r7_LQM2tf` 是 A3B 的 4 批在飞、fp8 KV + 30/18 试验（§9） |
| `data/round6/` | `dip_*` | TP-C dip 上限扫描（§4.6） |
| `data/qeval/` | `q9*`、`q10*` | PP2 精度（§3.7） |

TP-C dip 上限扫描是在同一个引擎上热切参数做的，用的是仓库内部脚本，没有放进 kit；原始结果在 `data/round6/dip_*`。

## 8. fused-MoE 调参（只涉及 A3B，README §6）

```bash
# 每张卡一个进程，各负责一部分 M（先把已发布的 JSON 复制到各自的输出目录当“参考”）：
CUDA_VISIBLE_DEVICES=0 python moe_tune.py --shape tp2 --out /tmp/moe0 --ms 1,4,16,32,64,128,256,512,2048,8192
CUDA_VISIBLE_DEVICES=1 python moe_tune.py --shape tp2 --out /tmp/moe1 --ms 2,8,24,48,96,192,384,1024,4096
python moe_merge.py /tmp/moe/E=128,N=384,device_name=<GPU>.json /tmp/moe0 /tmp/moe1
CUDA_VISIBLE_DEVICES=0 python moe_check.py /tmp/moe/E=128,N=384,device_name=<GPU>.json <已发布的>.json   # 独立复核
```

**以 `moe_check.py` 为准**：README §6 记录了调参器在两卡并行时给出过不可信的绝对时间（M = 48–512 差约 2 倍，原因未查明）。
`moe_tune.py` 要求新配置比已发布的快 8% 以上才替换。

## 9. 常见问题

- **引擎秒级“健康”但请求很慢、结果不对**：旧引擎没杀干净，新旧进程同绑端口。先 `het.py stop`，确认 `pgrep -f EngineCore` 为空、GPU 显存已释放，
  再 `up` + `start`。
- **启动卡在 `Waiting for creating a placement group`**：ray 集群已被杀，但没有重建。先 `het.py up`。PP2 主线若两级都落到 B 上，是没设
  `B_NUM_GPUS=1`（第 2 节）。
- **`tc ... Change operation not supported`**：有流量时 `tc replace` 偶发失败，`het.py tc` 会自动重试并核对，只要最终打印 `verified` 即可。
- **每次重启引擎后都要重新 `het.py tc set`**：限速不随引擎恢复；漏设的话 prefill 8K 的用时会低于物理下限。
- **冷加载很慢**：权重不在页缓存时，单个 shard 可能要 60–240 s。别在引擎加载期间另外读盘预热，两者会抢 IO。
- **p95 类时延对比**：必须同窗背靠背。邻居负载曾让同一系统的 p95 从 88 ms 涨到 141 ms。
