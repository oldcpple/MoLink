<div align="center">
    <img src="resources/images/original.png" width="200" height="200">
</div>

# MoLink v2: Heterogeneous Pipeline Serving over Constrained Networks

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![vLLM 0.23.0](https://img.shields.io/badge/vLLM-0.23.0-green.svg)](https://github.com/vllm-project/vllm/tree/v0.23.0)

**MoLink** serves one large LLM across machines that are far apart or poorly connected, and across GPUs of different classes.
**MoLink v2** is a rewrite of that idea as a small, default-off patch on top of upstream vLLM v0.23.0,
instead of the gRPC-based engine fork of v1. It targets one specific problem: with pipeline parallelism over a
slow link (100 Mbps – 1 Gbps), the activation transfer between stages dominates every step, and the GPUs sit idle.

## What v2 changes

| Technique | What it does |
|---|---|
| **`pp_link`** | Cross-machine PP transport over ZMQ instead of NCCL `isend/irecv`: 32 KiB framing, two priority classes, asynchronous send/receive. Alone it is ~1.01× stock; it is the carrier for the two byte-reduction techniques below. |
| **int4 boundary encoding** | Stage-boundary activations are group-quantized to int4 with round-to-nearest (int8 also available). |
| **Residual merging** | Only `s = h + r` crosses the link; the next stage recovers `RMSNorm(s)` exactly with a fused add+RMSNorm. Together with int4, cross-machine bytes drop to 0.14× of stock. |
| **Model Runner V2** | Use upstream's V2 executor so decode no longer serializes across the two stages. |
| **Control-plane trimming** (`--tok-tail`) | The scheduler stops re-sending full prompt+output token lists for requests not scheduled in the previous step. |
| **Predictive chunk scheduler** (optional, `--best-tpc`) | Fits step latency online and sizes prefill chunks to protect decode latency. |

Every change is off unless a `HETVLLM_*` environment variable is set, so without them the patched tree behaves like upstream v0.23.0.

## Results (headline)

Testbed: A = 4090 side, B = 3090 side, link throttled with `tc` to 100 / 250 / 500 / 1000 Mbps. Every baseline is stock vLLM on the same machines, the same split and the same code, measured in the same time window.

**Main line, PP2 (1×RTX 4090 | 1×RTX 3090, Qwen3-8B, 20/16 layer split)**

| Metric | Result |
|---|---|
| 12 paired tests (4 workloads × 100/250/1000 Mbps), geometric mean vs stock | **1.97×** (100 / 250 / 1000 Mbps: 3.61× / 1.83× / 1.16×) |
| Overload at 250 Mbps (300 s of arrivals, 155 requests) meeting all latency targets | 109 / 155 (`--best`), 151 / 155 (`--best-tpc`) vs 0 / 155; median TTFT 1.6 s vs 134 s |
| Ablation (vs stock) | pp_link alone 1.00× → +merging 1.37× / +int4 1.67× → both 1.91× |
| Bubble rate, 250 Mbps, 24/12 split, A / B | 40.8% / 38.6% vs 89.2% / 80.6% (stock, 20/16) |
| Accuracy (WikiText-2, MMLU, ARC-C, GSM8K) | bf16 / int8 / int4 indistinguishable from stock (int4 MMLU +0.03 pt, p = 0.87); int4 answer agreement 94–97% |
| Weak spot | At 1 Gbps small-batch decode is slower than stock (M=4: 0.77×, M=32: 0.94×) |

**Secondary topologies** (same patch, same `--best` configuration)

| Setup | Result |
|---|---|
| Qwen3-30B-A3B, TP2×PP2, 40 paired tests | 1.91× vs stock (1.54× vs stock with Model Runner V2 forced) |
| Qwen3-32B (dense), TP2×PP2 | 1.25× (1.67× at 100 Mbps) |
| Qwen3-30B-A3B, PP4 | 2.53× vs stock PP4 (1.90× vs stock V2) |

The advantage grows as the network gets slower. Each configuration was run once, in different time windows. The A3B / 32B / PP4 int4 numbers were measured
before the encoder was changed to round-to-nearest and were **not** re-measured. See [EVALUATION](docs/EVALUATION.md) (§8 limitations, §3.7 accuracy).
All numbers are from one cluster and one snapshot of the code; they do not transfer to other hardware without re-measuring.

## Quick start

```bash
# on BOTH machines
git clone https://github.com/vllm-project/vllm.git && cd vllm
git checkout 0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665          # v0.23.0
git apply /path/to/MoLink/patch/hetvllm-vllm-v0.23.0.patch
uv venv --python 3.12 && . .venv/bin/activate
VLLM_USE_PRECOMPILED=1 uv pip install -e . --torch-backend=auto
uv pip install pyzmq aiohttp matplotlib

# on machine A: describe the cluster, then start the engine with the final configuration
cd MoLink/kit && cp cluster.env.example cluster.env && $EDITOR cluster.env
set -a; . ./cluster.env; set +a
python het.py up                      # ray: A is head, B joins
python het.py start --best && python het.py wait
```

Machine B must be reachable by key-based, non-interactive ssh. The full procedure (one-shot paired benchmark, ablation,
bubble-rate and accuracy runs, expected results and tolerances) is in [docs/REPRODUCE.md](docs/REPRODUCE.md).

## Repository layout

```
README.md              this file
docs/EVALUATION.md     full report: method, techniques, results, ablation, accuracy, limitations
docs/REPRODUCE.md      install, configure, run, expected results
patch/                 patch against vLLM v0.23.0 + per-file notes and env-var reference
kit/                   cluster launcher, benchmark/replay, ablation, bubble-rate and accuracy tools
data/                  raw replay JSON and summary CSVs behind every number and figure
figs/                  figures used in the report
make_figs.py           regenerates figs/ and data/*.csv from data/ (make_arch.py, make_pp2_models.py: fig01, fig16/17)
resources/images/      logo
```

## Relationship to MoLink v1

v1 (gRPC pipeline between nodes, vLLM 0.19.0+, `molink/` and `molinkv1/` packages) is kept on the `main` branch and is
not part of this branch. v2 does not reuse its code; it keeps the goal (LLM serving across distributed, heterogeneous,
consumer-grade resources) and replaces the mechanism.

## License

Apache 2.0, see [LICENSE](LICENSE). The patch applies to vLLM, which is also Apache 2.0.

## Citation

If you find MoLink useful for your research or projects, please cite our paper:

Lewei Jin, Kui Zhang, Yongqi Chen, Zhuoyifan, Renjie Li, Yi Gao, Bowei Yang, Zhengong Cai, and Wei Dong. Distributed LLM Serving on Consumer-Grade GPUs by Reconciling Computation and Communication. In *Findings of the Association for Computational Linguistics: EMNLP 2025*, pages 17633–17642, Suzhou, China, November 2025. Association for Computational Linguistics.

```bibtex
@inproceedings{jin-etal-2025-distributed,
  title = {Distributed {LLM} Serving on Consumer-Grade {GPU}s by Reconciling Computation and Communication},
  author = {Jin, Lewei and Zhang, Kui and Chen, Yongqi and Zhuoyifan and Li, Renjie and Gao, Yi and Yang, Bowei and Cai, Zhengong and Dong, Wei},
  editor = {Christodoulopoulos, Christos and Chakraborty, Tanmoy and Rose, Carolyn and Peng, Violet},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2025},
  month = nov,
  year = {2025},
  address = {Suzhou, China},
  publisher = {Association for Computational Linguistics},
  pages = {17633--17642},
  doi = {10.18653/v1/2025.findings-emnlp.957/},
  url = {https://aclanthology.org/2025.findings-emnlp.957/},
  isbn = {979-8-89176-335-7}
}
```
