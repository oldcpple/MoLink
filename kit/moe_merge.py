#!/usr/bin/env python
"""Merge per-GPU moe_tune outputs into one config JSON + summary.

Usage:
  python kit/moe_merge.py OUT.json DIR [DIR ...]
Each DIR must contain E=<E>,N=<N>,device_name=<dev>.json and its
.summary.txt from kit/moe_tune.py --out DIR. The M ranges may differ;
overlapping M is an error (so a stale run cannot silently win).
"""
import json
import os
import sys

out, dirs = sys.argv[1], sys.argv[2:]
merged, summary, src = {}, [], {}
for d in dirs:
    for f in os.listdir(d):
        if not f.endswith(".json"):
            continue
        cfg = json.load(open(os.path.join(d, f)))
        for k, v in cfg.items():
            if not k.isdigit():
                continue
            if k in merged:
                sys.exit(f"M={k} found in both {src[k]} and {d}")
            merged[k] = v
            src[k] = d
        sp = os.path.join(d, f.replace(".json", ".summary.txt"))
        if os.path.exists(sp):
            summary.extend(open(sp).read().splitlines())

order = sorted(merged, key=int)
res = {k: merged[k] for k in order}
res["triton_version"] = ""
json.dump(res, open(out, "w"), indent=2)
sp_out = out.replace(".json", ".summary.txt")
with open(sp_out, "w") as f:
    f.write("\n".join(summary) + "\n")
print(f"merged {len(order)} M values from {len(dirs)} runs -> {out}")
