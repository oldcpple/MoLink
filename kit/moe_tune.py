#!/usr/bin/env python
"""Tune vLLM Triton fused-MoE configs for Qwen3-30B-A3B shapes on the local GPU.

Shapes (K=2048, topk=8, bf16):
  tp2: E=128 local, N=384  (experts intermediate-sharded across 2 GPUs)
  ep2: E=64 local,  N=768  (64 full experts per GPU, global 128 + expert_map)

Writes JSON files named exactly like vLLM's config lookup expects, e.g.
  E=128,N=384,device_name=NVIDIA_GeForce_RTX_3090.json
so dropping them into vllm/model_executor/layers/fused_moe/configs/ makes the
engine pick them up automatically (no code change needed).

Measurement method (v2; v1 timed the default config first, with a cold GPU
and CPU-launch-bound eager calls, which inflated small-M "speedups"):
  * routing differs per call (cold expert weights, like successive layers),
  * every timing is a CUDA-graph replay of `reps` back-to-back MoE calls
    (kernel time only, like vLLM's decode graphs; no CPU launch overhead),
  * the GPU is warmed up with a big matmul loop first,
  * stage 1 screens all grid configs once; stage 2 re-measures the top-K plus
    the vLLM default (and the previous tuned config, if any) INTERLEAVED in
    random order over several rounds and takes medians,
  * stage 3 validates on freshly built graphs: default vs chosen, interleaved,
    median of many rounds. Only this number is reported as the speedup, and
    a config is kept only if it beats the default by > --min-gain, else the
    default config is written (so the JSON is never worse than no JSON).

Usage:
  CUDA_VISIBLE_DEVICES=2 python kit/moe_tune.py --shape tp2 --out /tmp/moe_cfg
"""
import argparse
import gc
import itertools
import json
import os
import random
import statistics

import torch


def warm_gpu(seconds=3.0):
    x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize()
    t0 = torch.cuda.Event(enable_timing=True)
    t1 = torch.cuda.Event(enable_timing=True)
    t0.record()
    while True:
        for _ in range(50):
            x @ x
        t1.record()
        torch.cuda.synchronize()
        if t0.elapsed_time(t1) > seconds * 1000:
            break


class Cand:
    """One config, compiled and captured into a CUDA graph of `reps` calls."""

    def __init__(self, name, cfg, run, reps, pool=None):
        self.name, self.cfg, self.reps = name, cfg, reps
        self.pool = pool
        self.times = []
        self.graph = None
        self.run = run

    def build(self):
        from vllm.model_executor.layers.fused_moe import override_config
        with override_config(self.cfg):
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for i in range(3):
                    self.run(i)         # compile + warm
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self.pool):
                for i in range(self.reps):
                    self.run(i)
        self.graph = g
        for _ in range(3):
            g.replay()
        torch.cuda.synchronize()

    def time_once(self):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        self.graph.replay()
        e1.record()
        torch.cuda.synchronize()
        t = e0.elapsed_time(e1) / self.reps
        self.times.append(t)
        return t

    def med(self):
        return statistics.median(self.times)


def interleave(cands, rounds):
    for _ in range(rounds):
        order = cands[:]
        random.shuffle(order)
        for c in order:
            c.time_once()


def grid_for(m):
    if m <= 32:
        bm = [16, 32]
    elif m <= 128:
        bm = [16, 32, 64]
    elif m <= 512:
        bm = [16, 32, 64, 128]
    else:
        bm = [32, 64, 128]
    bn = [32, 64, 128]
    bk = [64, 128, 256] if m <= 128 else [64, 128]
    gm = [1, 16]
    warps = [4, 8]
    stages = [2, 3, 4]
    return bm, bn, bk, gm, warps, stages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", choices=["tp2", "ep2"], required=True)
    ap.add_argument("--out", default="/tmp/moe_cfg")
    ap.add_argument("--topk-keep", type=int, default=6)
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--valid-rounds", type=int, default=25)
    ap.add_argument("--min-gain", type=float, default=0.08,
                    help="accept a new config only if it beats the reference "
                         "(previous tuned config if one exists, else vLLM "
                         "default) by more than this; smaller gains are noise")
    ap.add_argument("--valid-reps", type=int, default=3,
                    help="independent validation replicates (median of medians)")
    ap.add_argument("--ms", default="1,2,4,8,16,24,32,48,64,96,128,192,256,"
                    "384,512,1024,2048,4096,8192")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from vllm.model_executor.layers.fused_moe import fused_experts
    from vllm.model_executor.layers.fused_moe.fused_moe import (
        get_default_config)
    from vllm.platforms import current_platform

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = "cuda"
    K, topk = 2048, 8
    if args.shape == "tp2":
        E, N, ge, emap = 128, 384, 128, None
    else:
        E, N, ge, emap = 64, 768, 128, torch.arange(
            128, dtype=torch.int32, device=dev)
        emap[64:] = -1  # rank-0 view of an EP2 world

    dev_name = current_platform.get_device_name().replace(" ", "_")
    fname = f"E={E},N={N},device_name={dev_name}.json"
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, fname)

    w1 = torch.randn(E, 2 * N, K, device=dev, dtype=torch.bfloat16) * 0.02
    w2 = torch.randn(E, K, N, device=dev, dtype=torch.bfloat16) * 0.02
    ms = [int(x) for x in args.ms.split(",")]

    # previous tuned config for this device (if the user re-tunes)
    prev = {}
    if os.path.exists(path):
        prev = {int(k): v for k, v in json.load(open(path)).items()
                if k.isdigit()}

    warm_gpu()
    results, report = {}, []
    for m in ms:
        a = torch.randn(m, K, device=dev, dtype=torch.bfloat16)
        # a different random routing for every call inside a graph, so each
        # call reads (mostly) cold expert weights from HBM like successive
        # layers do in the real model (identical routing would keep the
        # weights in the 4090's 72 MB L2 and fake a 2x speedup at small M)
        NR = 24
        ids_l = [torch.stack([torch.randperm(ge, device=dev)[:topk]
                              for _ in range(m)]).to(torch.int32)
                 for _ in range(NR)]
        tw = torch.rand(m, topk, device=dev, dtype=torch.float32)

        def run(i, a=a, ids_l=ids_l, tw=tw):
            return fused_experts(a, w1, w2, tw, ids_l[i % NR],
                                 global_num_experts=ge, expert_map=emap)

        dcfg = dict(get_default_config(m, E, N, K, topk, None))
        reps = 20 if m <= 512 else (8 if m <= 2048 else 3)
        # graphs of one M are replayed strictly one at a time and their
        # outputs are never read, so they can share one private memory pool
        gpool = torch.cuda.graph_pool_handle()
        warm_gpu(0.5)

        # ---- stage 1: screen the grid (single interleaving-free pass)
        scr = []
        bm, bn, bk, gm, warps, stages = grid_for(m)
        for combo in itertools.product(bm, bn, bk, gm, warps, stages):
            cfg = {"BLOCK_SIZE_M": combo[0], "BLOCK_SIZE_N": combo[1],
                   "BLOCK_SIZE_K": combo[2], "GROUP_SIZE_M": combo[3],
                   "SPLIT_K": 1, "num_warps": combo[4],
                   "num_stages": combo[5]}
            c = Cand("grid", cfg, run, reps, gpool)
            try:
                c.build()
            except Exception:
                torch.cuda.synchronize()
                continue
            for _ in range(3):
                c.time_once()
            c.graph = None      # keep memory bounded; rebuild the finalists
            scr.append(c)
        scr.sort(key=lambda c: c.med())
        keep = scr[:args.topk_keep]
        for c in keep:
            c.build()
        del scr

        # ---- stage 2: interleaved re-measure incl. default and previous
        cands = list(keep)
        cd = Cand("default", dcfg, run, reps, gpool)
        cd.build()
        cands.append(cd)
        if m in prev:
            cp = Cand("prev", prev[m], run, reps, gpool)
            cp.build()
            cands.append(cp)
        for c in cands:
            c.times = []
        interleave(cands, args.rounds)
        best = min((c for c in cands if c.name != "default"),
                   key=lambda c: c.med())
        best_cfg = dict(best.cfg)
        for c in cands:
            c.graph = None
        del cands, keep

        # ---- stage 3: validation on fresh graphs.
        # The reference is the previous tuned config when one exists: a new
        # config must be better than what already ships, not merely better
        # than the default (the default can be much worse than prev, which
        # let small-M tweaks through in the first version).
        ref_name = "prev" if m in prev else "default"
        ref_cfg = prev[m] if m in prev else dcfg
        vs = {ref_name: [], "best": [], "default": []}
        for _ in range(args.valid_reps):
            cand = {ref_name: Cand(ref_name, ref_cfg, run, reps, gpool),
                    "best": Cand("best", best_cfg, run, reps, gpool),
                    "default": Cand("default", dcfg, run, reps, gpool)}
            for c in cand.values():
                c.build()
            interleave(list(cand.values()), args.valid_rounds)
            for k, c in cand.items():
                vs[k].append(c.med())
                c.graph = None
            del cand
        t = {k: statistics.median(v) for k, v in vs.items()}
        t_def, t_best, t_ref = t["default"], t["best"], t[ref_name]
        gain = t_ref / t_best - 1.0
        if gain > args.min_gain:
            final, t_final = best_cfg, t_best
        else:
            final, t_final = ref_cfg, t_ref
        results[m] = final
        report.append((m, t_def, t_final, t_def / t_final, best_cfg, gain,
                       "new" if final is best_cfg else ref_name))
        print(f"M={m:5d} default={t_def*1000:8.1f}us ref={t_ref*1000:8.1f}us "
              f"new={t_best*1000:8.1f}us vs_default={t_def/t_best:5.3f}x "
              f"vs_ref={t_ref/t_best:5.3f}x kept={'new' if final is best_cfg else ref_name} "
              f"{best_cfg}", flush=True)
        del a, ids_l, tw, run, best, cd
        gc.collect()
        torch.cuda.empty_cache()

    out = {str(m): results[m] for m in ms}
    out["triton_version"] = ""
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", path)
    with open(path.replace(".json", ".summary.txt"), "w") as f:
        f.write("# CUDA-graph kernel time per MoE layer call (us), medians of "
                f"{args.valid_rounds} interleaved rounds; validated on fresh graphs\n")
        for m, td, tf, sp, cfg, gain, ref in report:
            f.write(f"M={m}\tdefault_us={td*1000:.1f}\tfinal_us={tf*1000:.1f}\t"
                    f"speedup={sp:.3f}x\tkept={ref}\t"
                    f"raw_tuned_gain={gain*100:+.1f}%\n")


if __name__ == "__main__":
    main()
