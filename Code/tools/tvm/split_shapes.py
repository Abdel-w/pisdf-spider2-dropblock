#!/usr/bin/env python3
"""Split a union shape manifest into N balanced shards, one per tuning array task.

Tuning is per-kernel and embarrassingly parallel, but the kernels are not equal:
an R101 shard spans 2x256x56x56 down to 256x256x14x14, and a measurement on a big
conv costs more wall time than one on a small conv even at the same trial count.
So shards are packed greedily longest-first by MAC count rather than sliced in
order, which keeps the array's tasks finishing at roughly the same time instead
of leaving one straggler holding the assembly step.

Each shard is a valid manifest on its own, so a task runs

    gen_tvm_kernels.py --shapes-json shard_007.json --grains 1 --tune ...

Note --grains 1: the converter's manifests already enumerate every grain-divided
output-channel count, so re-expanding here would only re-derive shapes that are
already present (and split them across shards inconsistently).

    ./split_shapes.py shapes/r101_imagenet_union_tvm_shapes.json -n 16 -o shards/r101
"""
from __future__ import annotations

import argparse
import json
import os


def cost(cat: str, s: dict) -> int:
    """Rough relative tuning cost. Only the ordering matters."""
    if cat in ("conv", "conv2d"):
        return (s.get("oc", 1) * s.get("ic", 1) * s.get("kh", 1) * s.get("kw", 1)
                * s.get("oh", 1) * s.get("ow", 1))
    if cat in ("gemm", "gemm_bias"):
        return s.get("m", 1) * s.get("k", 1) * s.get("n", 1)
    if cat in ("pool", "maxpool"):
        return s.get("c", 1) * s.get("oh", s.get("ih", 1)) * s.get("ow", s.get("iw", 1))
    return 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest", help="union manifest to split")
    ap.add_argument("-n", "--shards", type=int, required=True)
    ap.add_argument("-o", "--outdir", required=True)
    args = ap.parse_args()

    with open(args.manifest) as fh:
        doc = json.load(fh)

    items = [(cat, s, cost(cat, s)) for cat, lst in doc.items() for s in lst]
    items.sort(key=lambda t: -t[2])

    n = max(1, min(args.shards, len(items)))
    shards: list[dict] = [{} for _ in range(n)]
    loads = [0] * n
    for cat, s, c in items:                     # greedy: always feed the lightest shard
        i = loads.index(min(loads))
        shards[i].setdefault(cat, []).append(s)
        loads[i] += c

    os.makedirs(args.outdir, exist_ok=True)
    for i, shard in enumerate(shards, start=1):
        dest = os.path.join(args.outdir, f"shard_{i:03d}.json")
        with open(dest, "w") as fh:
            json.dump(shard, fh, indent=1)
            fh.write("\n")

    total = sum(loads) or 1
    print(f"{len(items)} shapes -> {n} shards in {args.outdir}")
    for i, (shard, load) in enumerate(zip(shards, loads), start=1):
        k = sum(len(v) for v in shard.values())
        print(f"  shard_{i:03d}  {k:3d} kernels  {100.0 * load / total:5.1f}% of est. cost")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
