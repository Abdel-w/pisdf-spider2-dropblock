#!/usr/bin/env python3
"""Hand edit of PREESM-generated Spider2 code: feed the weights to the actors
straight from the read-only mmaps (src/common/spider2-weights.cpp) instead of
reading the weights files on every iteration.

Three generated weight loaders are recognised, in any generated/*.cpp file:

  * static  LOAD_WEIGHTS (kernels::LOADWEIGHTS)   -> SPLIT_WEIGHTS (FORK) -> actors
  * policy  LOAD_WEIGHTS (kernels::LOADWEIGHTS_P) -> SPLIT_WEIGHTS (FORK) -> actors
  * dynamic SPLIT_WEIGHTS (kernels::LOAD_SPLIT_WEIGHTS_FLOAT, the fused
            load+split actor of the block-drop backbone) -> actors, with
            keep-gated rates such as "(2304*keep_0) * 4"

Each weight edge then starts at its own EXTERN_IN interface pointing at
spider::user::weightsSlice(offset) (static model / backbone file) or
spider::user::policyWeightsSlice(offset) (policy file), with the SAME rate
expression as before. A keep-gated edge therefore still carries 0 bytes when
its block is dropped: the interface only changes where the bytes come from,
not how many flow. Offsets are the slices' full sizes (keep = 1) accumulated in
port order -- the layout the loaders read.

Before, every iteration (= every image) re-read the weights into FIFOs, and as
FIFOs move between iterations the conv actors also re-reordered their weights.
After: no read, no copy, and the pointer handed to an actor never changes and
never holds anything else -- which is what lets rt::conv2d_bias_impl() cache
the reordered weights.

One EXTERN_IN per consumer edge on purpose: a FORK downstream of an EXTERN_IN
segfaults in Spider2 (see include/common/spider2-weights.h).

Re-run after every PREESM regeneration; the script is idempotent.

usage: extern_weights.py [Code/generated]   (a directory, or .cpp files)
"""
import glob
import os
import re
import sys

MARK = "/* == EXTERN_WEIGHTS: weights come from the mmap (tools/preesm/extern_weights.py) == */"
SLICE_FN = {"LOADWEIGHTS": "spider::user::weightsSlice",
            "LOADWEIGHTS_P": "spider::user::policyWeightsSlice",
            "LOAD_SPLIT_WEIGHTS_FLOAT": "spider::user::weightsSlice"}


def fail(path, msg):
    sys.exit(f"{path}: {msg}")


def num(text):
    """Integer value of '432', '432.0' or '4.32E2' (the PREESM CLI writes the latter two)."""
    try:
        v = float(text)
    except ValueError:
        return None
    return int(v) if v == int(v) else None


def full_size(expr):
    """(full float count, [params]) of a weight rate 'N' or 'N*keep_i'."""
    e = expr.replace(" ", "")
    m = re.fullmatch(r"([0-9.]+)(?:\*([A-Za-z_]\w*))?", e)
    if not m:
        m = re.fullmatch(r"([A-Za-z_]\w*)\*([0-9.]+)", e)
        if not m:
            return None, None
        return num(m.group(2)), [m.group(1)]
    return num(m.group(1)), [m.group(2)] if m.group(2) else []


def param_value(src, name):
    # The PREESM CLI writes large values in scientific notation (4.4496488E7).
    m = re.search(r'"' + re.escape(name) + r'",\s*/\* = Value of the parameter = \*/\s*([0-9.]+(?:[eE][+-]?\d+)?)\)', src)
    return num(m.group(1)) if m else None


def drop_vertex(path, lines, name):
    i = next((k for k, l in enumerate(lines) if l.startswith(f"    auto *vertex_{name} =")), None)
    if i is None:
        fail(path, f"vertex {name} not found")
    j = i + 1
    while j < len(lines) and not re.match(r"    (auto \*vertex_|auto param_|/\* == Edge|return )", lines[j]):
        j += 1
    del lines[i:j]


def rewire(path, src, producer, kernel, total_expected, tag):
    """Replace every output edge of `producer` by an EXTERN_IN on the mmap."""
    rx = re.compile(
        r"(    /\* == Edge " + producer + r"\[(?P<name>[^\]]+)\] -> [^\n]*== \*/\n"
        r"    spider::api::createEdge\(/\* = Source vertex          = \*/  )vertex_" + producer + r",\n"
        r"(?P<port_line>\s*/\* = Source port ix         = \*/  )(?P<port>\d+),\n"
        r"(?P<rate_line>\s*/\* = Source rate expression = \*/ )\"\((?P<expr>[^\"]*)\) \* 4\"")
    edges = sorted(((int(m["port"]), m) for m in rx.finditer(src)), key=lambda t: t[0])
    if [p for p, _ in edges] != list(range(len(edges))) or not edges:
        fail(path, f"{producer}: output ports are not 0..n-1")
    offset, info = 0, {}
    for p, m in edges:
        n, params = full_size(m["expr"])
        if n is None:
            fail(path, f"{producer} port {p}: unsupported weight rate '{m['expr']}'")
        info[p] = (offset, params)
        offset += n
    if total_expected is None or offset != total_expected:
        fail(path, f"{producer}: slices cover {offset} floats, the loader provides {total_expected}")

    def repl(m):
        p = int(m["port"])
        off, params = info[p]
        v = f"vertex_EXTERN_{tag}_{p}"
        decl = (f"    auto *{v} = spider::api::createExternInputInterface(graph, \"EXTERN_{tag}_{p}\",\n"
                f"                  {SLICE_FN[kernel]}({off}));  /* {m['name']} */\n")
        if params:
            decl += f"    spider::api::addInputParamsToVertex({v}, {{ " \
                    + ", ".join(f"param_{q}" for q in params) + " });\n"
        return (decl + m.group(1) + f"{v},\n" + m["port_line"] + "0,\n" + m["rate_line"]
                + f"\"({m['expr']}) * 4\"")

    return rx.sub(repl, src), len(edges), offset


def patch(path):
    src = open(path).read()
    if MARK in src:
        return f"{os.path.basename(path)}: already patched"
    loaders = re.findall(r"auto \*vertex_(\w+) = spider::api::createVertexFromType\([^;]*?"
                         r"kernels::(LOADWEIGHTS_P|LOADWEIGHTS|LOAD_SPLIT_WEIGHTS_FLOAT)\);", src, re.S)
    if not loaders:
        return None
    report = []
    for vname, kernel in loaders:
        if kernel == "LOAD_SPLIT_WEIGHTS_FLOAT":
            # Fused load+split actor (no input): first refinement param = sizeWeights_FLOAT_<n>.
            size = re.search(r"addInputRefinementParamToVertex\(vertex_" + vname
                             + r", param_(sizeWeights_FLOAT_\w+)\)", src)
            total = param_value(src, size.group(1)) if size else None
            src, n, cov = rewire(path, src, vname, kernel, total, "W")
            drop = [vname]
        else:
            # LOAD_WEIGHTS -> SPLIT_WEIGHTS (FORK); the loader must start at offset 0.
            off = re.search(r"addInputRefinementParamToVertex\(vertex_" + vname + r", param_(offset_\w+)\)", src)
            if not off or param_value(src, off.group(1)) != 0:
                fail(path, f"{vname} does not read its weights from offset 0")
            edge = re.search(r"    /\* == Edge " + vname + r"\[output\] -> \[input\](\w+) == \*/\n"
                             r"    spider::api::createEdge\([^;]*;[^\n]*\n\n?", src)
            if not edge:
                fail(path, f"{vname} does not feed a SPLIT_WEIGHTS fork")
            split = edge.group(1)
            rate = re.search(r"Source rate expression = \*/ \"\(([^)]*)\) \* 4\"", edge.group(0))
            src = src.replace(edge.group(0), "", 1)
            tag = "PW" if kernel == "LOADWEIGHTS_P" else "W"
            src, n, cov = rewire(path, src, split, kernel, num(rate.group(1)) if rate else None, tag)
            drop = [vname, split]
        lines = src.split("\n")
        for v in drop:
            drop_vertex(path, lines, v)
        src = "\n".join(lines)
        if re.search(r"\bvertex_(" + "|".join(drop) + r")\b", src):
            fail(path, f"{', '.join(drop)} still referenced after the rewrite")
        report.append(f"{n} edges of {kernel} ({cov} floats) now read the mmap; removed {', '.join(drop)}")

    src = src.replace('#include "spider2-application.h"\n',
                      '#include "spider2-application.h"\n#include "spider2-weights.h"\n', 1)
    src = MARK + "\n" + src
    open(path, "w").write(src)
    return f"{os.path.basename(path)}: " + "; ".join(report)


def main():
    files = []
    for a in sys.argv[1:] or ["generated"]:
        files += sorted(glob.glob(os.path.join(a, "*.cpp"))) if os.path.isdir(a) else [a]
    done = [r for r in map(patch, files) if r]
    if not done:
        sys.exit("no weight loader found (nothing to do)")
    print("\n".join(done))


if __name__ == "__main__":
    main()
