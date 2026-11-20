#!/usr/bin/env python
"""Independent cross-check for moe_tune.py output.

Times the vLLM default config, an OLD tuned JSON and a NEW tuned JSON for the
same M values, interleaved in random order on fresh CUDA graphs, and reports
medians.  Run on an otherwise idle GPU.

  CUDA_VISIBLE_DEVICES=0 python kit/moe_check.py NEW.json [OLD.json]
"""
import json
import random
import statistics
import sys

import torch


def warm(sec=3.0):
    x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    t0, t1 = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    t0.record()
    while True:
        for _ in range(50):
            x @ x
        t1.record()
        torch.cuda.synchronize()
        if t0.elapsed_time(t1) > sec * 1000:
            return


def graph_of(fn, reps, pool):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for i in range(5):
            fn(i)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, pool=pool):
        for i in range(reps):
            fn(i)
    g.replay()
    torch.cuda.synchronize()
    return g


def main():
    new_p, old_p = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else None)
    from vllm.model_executor.layers.fused_moe import fused_experts, override_config
    from vllm.model_executor.layers.fused_moe.fused_moe import get_default_config

    new = {int(k): v for k, v in json.load(open(new_p)).items() if k.isdigit()}
    old = ({int(k): v for k, v in json.load(open(old_p)).items() if k.isdigit()}
           if old_p else {})
    E, N, K, topk = 128, 384, 2048, 8
    random.seed(1)
    torch.manual_seed(1)
    w1 = torch.randn(E, 2 * N, K, device="cuda", dtype=torch.bfloat16) * 0.02
    w2 = torch.randn(E, K, N, device="cuda", dtype=torch.bfloat16) * 0.02
    warm()
    print("M      default     old       new     old/default  new/default  new/old")
    for m in [1, 8, 16, 64, 96, 128, 256, 384, 512, 1024, 2048, 4096, 8192]:
        a = torch.randn(m, K, device="cuda", dtype=torch.bfloat16)
        NR = 24
        ids_l = [torch.stack([torch.randperm(E, device="cuda")[:topk]
                              for _ in range(m)]).to(torch.int32)
                 for _ in range(NR)]
        tw = torch.rand(m, topk, device="cuda", dtype=torch.float32)
        reps = 20 if m <= 512 else (8 if m <= 2048 else 3)
        pool = torch.cuda.graph_pool_handle()
        cfgs = {"default": get_default_config(m, E, N, K, topk, None),
                "new": new[m]}
        if m in old:
            cfgs["old"] = old[m]
        gs = {}
        for name, cfg in cfgs.items():
            with override_config(cfg):
                gs[name] = graph_of(
                    lambda i: fused_experts(a, w1, w2, tw, ids_l[i % NR],
                                            global_num_experts=E),
                    reps, pool)
        times = {k: [] for k in gs}
        for _ in range(25):
            order = list(gs)
            random.shuffle(order)
            for name in order:
                e0, e1 = (torch.cuda.Event(enable_timing=True)
                          for _ in range(2))
                e0.record()
                gs[name].replay()
                e1.record()
                torch.cuda.synchronize()
                times[name].append(e0.elapsed_time(e1) / reps)
        t = {k: statistics.median(v) * 1000 for k, v in times.items()}
        gs.clear()
        torch.cuda.empty_cache()
        print(f"{m:5d} {t['default']:9.1f} " +
              (f"{t.get('old', float('nan')):9.1f} " if old_p else " " * 9) +
              f"{t['new']:9.1f}  " +
              (f"{t['default']/t['old']:9.3f}x " if old_p else " " * 10) +
              f"{t['default']/t['new']:9.3f}x  " +
              (f"{t['old']/t['new']:8.3f}x" if old_p else ""))


if __name__ == "__main__":
    main()
