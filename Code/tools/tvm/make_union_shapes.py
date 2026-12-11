#!/usr/bin/env python3
"""Merge TVM kernel-shape manifests (<model>_tvm_shapes.json, written by the
ONNX->PiSDF converter in backend="tvm" mode) into one union manifest per model
family, so a single kernel library serves every model of the family -- unfused
and Nimble-style fused alike (categories conv, pool, gemm, conv_relu,
conv_add_relu, gemm_bias, gemm_bias_sigmoid, ...).

Shapes are de-duplicated per category, keeping first-seen order. Grain variants
(TargetParallelism 1/2/4/8) are added later by gen_tvm_kernels.py --grains, so
the inputs only need the ungrained shapes (already-grained ones are harmless).

usage: make_union_shapes.py -o shapes/cifar_union_tvm_shapes.json in1.json in2.json ...
"""
import argparse
import json
import os


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()

    union, seen, report = {}, {}, []
    for path in a.inputs:
        data = json.load(open(path))
        new = 0
        for cat, shapes in data.items():
            if not isinstance(shapes, list):
                continue
            keys = seen.setdefault(cat, set())
            for s in shapes:
                k = json.dumps(s, sort_keys=True)
                if k not in keys:
                    keys.add(k)
                    union.setdefault(cat, []).append(s)
                    new += 1
        total = sum(len(v) for v in data.values() if isinstance(v, list))
        report.append(f"  {os.path.basename(path):45s} {total:4d} shapes  (+{new} new)")

    json.dump(union, open(a.out, "w"), indent=1)
    print(f"{a.out}: " + ", ".join(f"{len(v)} {k}" for k, v in union.items()))
    print("\n".join(report))


if __name__ == "__main__":
    main()
