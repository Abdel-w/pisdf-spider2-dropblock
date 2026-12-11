#!/usr/bin/env python3
"""Build the Apache TVM kernel library consumed by the TVM actor backend.

Compiles the kernels of the TVM-backed actors (src/TVM/*_actors.cpp) from a shape
manifest (--shapes-json, see shapes/). Emits ONE shared library holding one exported
function per kernel:

  shape-specialised   conv2d_bias_oc<..>_ic<..>_k<..>_s<..>_d<..>_i<..>_p<..>_o<..>
                      avgpool2d_c<..>_i<..>_k<..>_s<..>_p<..>_o<..>_cip<0|1>
                      matmul_m<M>_k<K>_n<N>
                      conv2d_oc<..>_ic<..>_k<..>_s<..>_d<..>_i<..>_p<..>_o<..>  (no bias)
                      maxpool2d_c<..>_i<..>_k<..>_s<..>_p<..>_o<..>
                      gemm_bias_m<M>_k<K>_n<N>  (ONNX Gemm, alpha=1/beta=1/no transpose)
  shape-generic       relu_dyn, sigmoid_dyn, add_same_dyn, global_avgpool_dyn, matmul_dyn

The mangling below is the contract with the C++ side (name_conv2d_bias(),
name_avgpool2d(), name_matmul(), name_conv2d(), name_maxpool2d(), name_gemm()
in every actor file src/TVM/<model>_actors.cpp).  Change one, change both.

Typical use (usually through build_kernel_lib.sh):

    python3 gen_tvm_kernels.py --verify --mcpu x86-64-v3 \\
            --shapes-json shapes/cifar_union_tvm_shapes.json --grains 1 \\
            -o cifar_tvm_kernels.so

Without --shapes-json, the shapes are derived from the ResNet-32 / CIFAR-10 topology
(16/32/64 channels, 5 basic blocks per stage, 32x32 input), crossed with the
channel-grain factors the PiSDF graph may split conv outputs into.

Kernels contain NO parallel loops on purpose: Spider2 provides the parallelism
across actors, and a TVM thread pool inside an actor would fight it (same reason
the oneDNN path pins omp_set_num_threads(1)).  The conv bias is folded into the reduction
and pooling scales inside its reduction, so those stages need no scratch buffer; the convolution does
materialise its zero-padded input, which costs one workspace allocation per
firing and buys a 3-4.5x speedup over predicating the padding inline.
Entry buffers are declared with --buffer-align 4 so the kernels tolerate the
Spider2 FIFO pointers they are actually handed.

Tested against TVM 0.25 (tvm-ffi).  The shims below also accept the pre-0.20
layout (tvm.tir.Schedule, tvm.nd.array).
"""

import argparse
import json
import os
import re
import sys

import numpy as np

try:
    import tvm
    from tvm import te, topi
except ImportError:  # pragma: no cover
    sys.exit("error: Apache TVM is not importable. Install it and set PYTHONPATH "
             "(e.g. export PYTHONPATH=$TVM_HOME/python), or run this script with "
             "the interpreter of a venv that has it.")


# ---------------------------------------------------------------------------
# Version shims.  TVM 0.25 moved a lot: tvm.tir -> tvm.tirx for IR nodes,
# tvm.tir.Schedule -> tvm.s_tir.Schedule (with get_block -> get_sblock), and
# tvm.nd.array -> tvm.runtime.tensor.
# ---------------------------------------------------------------------------
TIR = getattr(tvm, "tirx", None) or tvm.tir

if hasattr(tvm, "s_tir"):
    from tvm.s_tir import Schedule as _Schedule
else:  # pragma: no cover - older TVM
    _Schedule = tvm.tir.Schedule


def make_tensor(np_array):
    ctor = getattr(tvm.runtime, "tensor", None)
    if ctor is not None:
        return ctor(np_array)
    return tvm.nd.array(np_array)  # pragma: no cover - older TVM


def get_block(sch, name):
    """Schedule.get_sblock (0.25) / Schedule.get_block (older)."""
    getter = getattr(sch, "get_sblock", None) or sch.get_block
    return getter(name)


def physical_core_count():
    """Number of physical cores, for the llvm target's num-cores attribute.

    meta_schedule refuses to tune an llvm target that has no num-cores, and it
    wants physical cores, not hyperthreads. os.cpu_count() reports logical CPUs
    (and on hybrid P/E parts the two differ by more than a factor of two), so
    prefer the distinct (physical id, core id) pairs in /proc/cpuinfo."""
    try:
        cores = set()
        with open("/proc/cpuinfo") as fh:
            block = {}
            for line in fh:
                line = line.strip()
                if not line:
                    if "physical id" in block and "core id" in block:
                        cores.add((block["physical id"], block["core id"]))
                    block = {}
                elif ":" in line:
                    key, val = line.split(":", 1)
                    block[key.strip()] = val.strip()
            if "physical id" in block and "core id" in block:
                cores.add((block["physical id"], block["core id"]))
        if cores:
            return len(cores)
    except OSError:
        pass
    return os.cpu_count() or 1


def build_module(mod, target):
    # Prefer tvm.build: on versions that have both, it is the TIR-oriented entry
    # point, while tvm.compile dispatches on the input IR and may hand back a
    # relax Executable rather than a runtime Module.
    fn = getattr(tvm, "build", None) or tvm.compile
    return fn(mod, target=target)


def emax(a, b):
    """Elementwise max.  te.max is the *reduction* form (expr, axis)."""
    return TIR.max(a, b)


# ---------------------------------------------------------------------------
# Entry-buffer alignment.
#
# TVM gives every entry buffer data_alignment = kAllocAlignment (64), because
# its own allocator guarantees that, and the LLVM backend then emits *aligned*
# vector moves (vmovaps).  Spider2 hands actors FIFO pointers aligned to
# alignof(uint64_t) == 8, so those kernels fault — as a SIGSEGV inside the
# kernel that looks like an out-of-bounds access, not an alignment error.
#
# Declaring the entry buffers with a smaller alignment makes the backend emit
# unaligned moves (vmovups) instead, which on any post-Nehalem x86 costs
# nothing when the data does happen to be aligned.  There is no API to set this
# on a PrimFunc built by te.create_prim_func, so round-trip through TVMScript,
# where the alignment is an explicit argument.  --verify covers the result.
# ---------------------------------------------------------------------------
_RE_BUFFER = re.compile(r'T\.Buffer\((\([^()]*\)), ("[a-z0-9_]+")\)')
_RE_MATCH_BUFFER = re.compile(r'T\.match_buffer\((var_\w+), (\([^()]*\))\)')


def relax_entry_alignment(func, align, verbose=False):
    if not align or align >= 64:
        return func
    try:
        from tvm.script import from_source
    except ImportError:  # pragma: no cover
        return func

    lines = func.script().splitlines()
    changed = False
    for i, line in enumerate(lines):
        stripped = line.lstrip()
        # Static shapes appear as T.Buffer(...) in the signature; symbolic ones
        # as `name = T.match_buffer(var_x, ...)` in the body.  Internal scratch
        # buffers use T.sblock_alloc_buffer and are untouched.
        new = line
        if stripped.startswith("def "):
            new = _RE_BUFFER.sub(rf'T.Buffer(\1, \2, align={align})', new)
        new = _RE_MATCH_BUFFER.sub(rf'T.match_buffer(\1, \2, align={align})', new)
        if new != line:
            lines[i] = new
            changed = True
    if not changed:
        if verbose:
            print("    [align] no entry buffers matched, leaving alignment at 64")
        return func
    try:
        return from_source("\n".join(lines))
    except Exception as exc:  # noqa: BLE001
        print(f"    [align] round-trip failed ({exc}); keeping 64-byte alignment")
        return func


F32 = "float32"


# ---------------------------------------------------------------------------
# Kernel names — must match the C++ actor file exactly.
# ---------------------------------------------------------------------------
def name_conv2d_bias(oc, ic, kh, kw, sh, sw, dh, dw, ih, iw, pt, pl, pb, pr, oh, ow):
    return (f"conv2d_bias_oc{oc}_ic{ic}_k{kh}_{kw}_s{sh}_{sw}_d{dh}_{dw}"
            f"_i{ih}_{iw}_p{pt}_{pl}_{pb}_{pr}_o{oh}_{ow}")


# Fused kernels (conv+ReLU, conv+Add+ReLU, Gemm+Sigmoid: the ONNX graph is fused the way
# Nimble does it before conversion). Same mangling as their unfused base.
def name_conv2d_bias_relu(oc, ic, kh, kw, sh, sw, dh, dw, ih, iw, pt, pl, pb, pr, oh, ow):
    return "conv2d_bias_relu" + name_conv2d_bias(
        oc, ic, kh, kw, sh, sw, dh, dw, ih, iw, pt, pl, pb, pr, oh, ow)[len("conv2d_bias"):]


def name_conv2d_bias_add_relu(oc, ic, kh, kw, sh, sw, dh, dw, ih, iw, pt, pl, pb, pr, oh, ow):
    return "conv2d_bias_add_relu" + name_conv2d_bias(
        oc, ic, kh, kw, sh, sw, dh, dw, ih, iw, pt, pl, pb, pr, oh, ow)[len("conv2d_bias"):]


def name_gemm_sigmoid(m, k, n):
    return f"gemm_bias_sigmoid_m{m}_k{k}_n{n}"


def name_avgpool2d(c, ih, iw, ph, pw, sh, sw, pt, pl, pb, pr, oh, ow, cip):
    return (f"avgpool2d_c{c}_i{ih}_{iw}_k{ph}_{pw}_s{sh}_{sw}"
            f"_p{pt}_{pl}_{pb}_{pr}_o{oh}_{ow}_cip{1 if cip else 0}")


def name_matmul(m, k, n):
    return f"matmul_m{m}_k{k}_n{n}"


def name_conv2d(oc, ic, kh, kw, sh, sw, dh, dw, ih, iw, pt, pl, pb, pr, oh, ow):
    return (f"conv2d_oc{oc}_ic{ic}_k{kh}_{kw}_s{sh}_{sw}_d{dh}_{dw}"
            f"_i{ih}_{iw}_p{pt}_{pl}_{pb}_{pr}_o{oh}_{ow}")


def name_maxpool2d(c, ih, iw, ph, pw, sh, sw, pt, pl, pb, pr, oh, ow):
    return (f"maxpool2d_c{c}_i{ih}_{iw}_k{ph}_{pw}_s{sh}_{sw}"
            f"_p{pt}_{pl}_{pb}_{pr}_o{oh}_{ow}")


def name_gemm(m, k, n):
    return f"gemm_bias_m{m}_k{k}_n{n}"


# ---------------------------------------------------------------------------
# Operator definitions (TE compute).  Each returns the argument list, output last.
# ---------------------------------------------------------------------------
def te_conv2d_bias(oc, ic, kh, kw, sh, sw, dh, dw, ih, iw, pt, pl, pb, pr, oh, ow):
    src = te.placeholder((1, ic, ih, iw), name="src", dtype=F32)
    wgt = te.placeholder((oc, ic, kh, kw), name="weight", dtype=F32)
    bias = te.placeholder((oc,), name="bias", dtype=F32)
    # topi padding tuple order is (top, left, bottom, right); dilation follows the
    # ONNX convention (1 == no dilation), unlike oneDNN's dilation-1 encoding.
    conv = topi.nn.conv2d_nchw(src, wgt, stride=(sh, sw), padding=(pt, pl, pb, pr),
                               dilation=(dh, dw), out_dtype=F32)
    # The bias is a separate TE stage here; schedule_conv() then folds it into the
    # reduction with fuse_reduction_epilogue, which removes the intermediate
    # buffer.  It cannot be expressed as one stage up front: reductions must be
    # the whole body of a compute, reverse_compute_inline refuses a reduction
    # producer, and te.sum(..., init=bias) is silently dropped (verified on 0.25 —
    # it produced a plain unbiased sum).
    out = te.compute((1, oc, oh, ow),
                     lambda n, c, y, x: conv[n, c, y, x] + bias[c],
                     name="out")
    return [src, wgt, bias, out]


def te_conv2d_bias_post(oc, ic, kh, kw, sh, sw, dh, dw, ih, iw, pt, pl, pb, pr, oh, ow,
                        residual=False):
    """relu(conv(src) + bias [+ z]) -- te_conv2d_bias with a final elementwise
    stage "post". The bias stage keeps the name "out" so schedule_conv() folds
    it into the reduction exactly as for the unfused kernel; "post" (residual
    add + relu) is then a separate elementwise stage in the manual schedule,
    and gets inlined/fused by MetaSchedule when --tune is on.
    Argument order: src, weight, bias, [z], out."""
    src, wgt, bias, out = te_conv2d_bias(oc, ic, kh, kw, sh, sw, dh, dw, ih, iw,
                                         pt, pl, pb, pr, oh, ow)
    zero = TIR.const(0.0, F32)
    if residual:
        z = te.placeholder((1, oc, oh, ow), name="z", dtype=F32)
        post = te.compute((1, oc, oh, ow),
                          lambda n, c, y, x: emax(out[n, c, y, x] + z[n, c, y, x], zero),
                          name="post")
        return [src, wgt, bias, z, post]
    post = te.compute((1, oc, oh, ow),
                      lambda n, c, y, x: emax(out[n, c, y, x], zero), name="post")
    return [src, wgt, bias, post]


def te_gemm_sigmoid(m, k, n):
    a, b, bias, y = te_gemm(m, k, n)
    post = te.compute((m, n), lambda i, j: te.sigmoid(y[i, j]), name="post")
    return [a, b, bias, post]


def te_avgpool2d(c, ih, iw, ph, pw, sh, sw, pt, pl, pb, pr, oh, ow, cip):
    src = te.placeholder((1, c, ih, iw), name="src", dtype=F32)
    padded = (pt or pl or pb or pr)

    if padded:
        data = te.compute(
            (1, c, ih + pt + pb, iw + pl + pr),
            lambda n, cc, y, x: te.if_then_else(
                te.all(y >= pt, y < ih + pt, x >= pl, x < iw + pl),
                src[n, cc, y - pt, x - pl], TIR.const(0.0, F32)),
            name="pad")
    else:
        data = src

    rh = te.reduce_axis((0, ph), name="rh")
    rw = te.reduce_axis((0, pw), name="rw")

    if cip or not padded:
        # Divisor is a compile-time constant, so scale each tap inside the
        # reduction: one block, no intermediate buffer, no workspace allocation
        # at runtime.  (Every pool in this model is unpadded, so this is the path
        # that actually runs.)
        inv = TIR.const(1.0 / float(ph * pw), F32)
        out = te.compute(
            (1, c, oh, ow),
            lambda n, cc, y, x: te.sum(data[n, cc, y * sh + rh, x * sw + rw] * inv,
                                       axis=[rh, rw]),
            name="out")
    else:
        # count_include_pad=0: divide by the number of *valid* (non-pad) taps,
        # matching oneDNN's pooling_avg_exclude_padding.  The divisor varies per
        # output position, so this variant keeps a second stage and does allocate
        # a workspace buffer at runtime.
        total = te.compute(
            (1, c, oh, ow),
            lambda n, cc, y, x: te.sum(data[n, cc, y * sh + rh, x * sw + rw], axis=[rh, rw]),
            name="pool_sum")
        ch = te.reduce_axis((0, ph), name="ch")
        cw = te.reduce_axis((0, pw), name="cw")
        cnt = te.compute(
            (oh, ow),
            lambda y, x: te.sum(
                te.if_then_else(
                    te.all(y * sh + ch >= pt, y * sh + ch < ih + pt,
                           x * sw + cw >= pl, x * sw + cw < iw + pl),
                    TIR.const(1.0, F32), TIR.const(0.0, F32)),
                axis=[ch, cw]),
            name="valid_count")
        out = te.compute(
            (1, c, oh, ow),
            lambda n, cc, y, x: total[n, cc, y, x] / emax(cnt[y, x], TIR.const(1.0, F32)),
            name="out")
    return [src, out]


def te_matmul(m, k, n):
    a = te.placeholder((m, k), name="A", dtype=F32)
    b = te.placeholder((k, n), name="B", dtype=F32)
    rk = te.reduce_axis((0, k), name="rk")
    c = te.compute((m, n), lambda i, j: te.sum(a[i, rk] * b[rk, j], axis=rk), name="C")
    return [a, b, c]


def te_conv2d(oc, ic, kh, kw, sh, sw, dh, dw, ih, iw, pt, pl, pb, pr, oh, ow):
    """Conv2D without bias -- same as te_conv2d_bias minus the epilogue stage."""
    src = te.placeholder((1, ic, ih, iw), name="src", dtype=F32)
    wgt = te.placeholder((oc, ic, kh, kw), name="weight", dtype=F32)
    conv = topi.nn.conv2d_nchw(src, wgt, stride=(sh, sw), padding=(pt, pl, pb, pr),
                               dilation=(dh, dw), out_dtype=F32)
    return [src, wgt, conv]


def te_maxpool2d(c, ih, iw, ph, pw, sh, sw, pt, pl, pb, pr, oh, ow):
    src = te.placeholder((1, c, ih, iw), name="src", dtype=F32)
    padded = (pt or pl or pb or pr)
    neg_inf = TIR.const(float("-inf"), F32)

    if padded:
        # Pad with -inf, not 0: a zero pad tap must never win the max against a
        # legitimate negative input (unlike avgpool2d, where a 0 pad contributes
        # correctly to a sum).
        data = te.compute(
            (1, c, ih + pt + pb, iw + pl + pr),
            lambda n, cc, y, x: te.if_then_else(
                te.all(y >= pt, y < ih + pt, x >= pl, x < iw + pl),
                src[n, cc, y - pt, x - pl], neg_inf),
            name="pad")
    else:
        data = src

    rh = te.reduce_axis((0, ph), name="rh")
    rw = te.reduce_axis((0, pw), name="rw")
    out = te.compute(
        (1, c, oh, ow),
        lambda n, cc, y, x: te.max(data[n, cc, y * sh + rh, x * sw + rw], axis=[rh, rw]),
        name="out")
    return [src, out]


def te_gemm(m, k, n):
    """ONNX Gemm, TVM-compiled tier: alpha=1, beta=1, transA=0, transB=0 baked
    in (the C++ side only calls this kernel when those hold at runtime; any
    other combination uses the reference loop instead). The bias-add is a
    second stage named "Y" so schedule_gemm() can fuse it into the reduction
    with fuse_reduction_epilogue -- same trick as te_conv2d_bias, and for the
    same reason: te.sum(..., init=bias) silently drops the bias on this TVM
    version (see te_conv2d_bias's comment)."""
    a = te.placeholder((m, k), name="A", dtype=F32)
    b = te.placeholder((k, n), name="B", dtype=F32)
    bias = te.placeholder((n,), name="bias", dtype=F32)
    rk = te.reduce_axis((0, k), name="rk")
    raw = te.compute((m, n), lambda i, j: te.sum(a[i, rk] * b[rk, j], axis=rk), name="C")
    out = te.compute((m, n), lambda i, j: raw[i, j] + bias[j], name="Y")
    return [a, b, bias, out]


def te_relu_dyn():
    n = te.var("n")
    a = te.placeholder((n,), name="src", dtype=F32)
    return [a, topi.nn.relu(a)]


def te_sigmoid_dyn():
    n = te.var("n")
    a = te.placeholder((n,), name="src", dtype=F32)
    return [a, topi.sigmoid(a)]


def te_add_same_dyn():
    n = te.var("n")
    a = te.placeholder((n,), name="a", dtype=F32)
    b = te.placeholder((n,), name="b", dtype=F32)
    return [a, b, te.compute((n,), lambda i: a[i] + b[i], name="out")]


def te_global_avgpool_dyn():
    # The actor presents the input as [depth, spatialSize], so a single symbolic
    # kernel covers every (depth, spatial) pair in the model.
    d = te.var("d")
    s = te.var("s")
    a = te.placeholder((d, s), name="src", dtype=F32)
    rs = te.reduce_axis((0, s), name="rs")
    # A reduction has to be the whole body of a compute, so scale each element
    # inside the sum rather than dividing afterwards — that keeps it to a single
    # stage with no intermediate buffer (and so no runtime workspace).
    out = te.compute((d,), lambda i: te.sum(a[i, rs] / s.astype(F32), axis=rs), name="out")
    return [a, out]


def te_matmul_dyn():
    m, k, n = te.var("m"), te.var("k"), te.var("n")
    a = te.placeholder((m, k), name="A", dtype=F32)
    b = te.placeholder((k, n), name="B", dtype=F32)
    rk = te.reduce_axis((0, k), name="rk")
    c = te.compute((m, n), lambda i, j: te.sum(a[i, rk] * b[rk, j], axis=rk), name="C")
    return [a, b, c]


# ---------------------------------------------------------------------------
# Scheduling.
#
# Every primitive below goes through the TIR schedule, which validates each
# transform and refuses anything that would change semantics — an accepted
# schedule cannot silently produce wrong numbers.  Failures are caught and the
# kernel falls back to the unscheduled (still correct, slower) form.  --verify
# is the backstop for the formulations the scheduler cannot check.
# ---------------------------------------------------------------------------
def _try(fn, what, verbose):
    try:
        fn()
        return True
    except Exception as exc:  # noqa: BLE001 - schedule primitives raise broadly
        if verbose:
            print(f"    [sched] skipped {what}: {exc}")
        return False


def vec_factor(extent):
    if not isinstance(extent, int):
        return 8   # symbolic: split with a predicate
    for f in (16, 8, 4):
        if extent % f == 0:
            return f
    return 0


def schedule_spatial_reduction(sch, block_name, ow, verbose=False):
    """Vectorise the output-width loop of an NCHW reduction block.

    Loop nest is [n, c, y, x, reduction...]; the width loop is split and sunk
    below the reduction axes so the accumulator is a vector register.
    """
    try:
        blk = get_block(sch, block_name)
    except Exception:
        return None
    loops = sch.get_loops(blk)
    if len(loops) < 5:
        return loops
    spatial, reds = loops[:4], loops[4:]
    vec = vec_factor(ow)
    if vec:
        def do_vec():
            xo, xi = sch.split(spatial[3], factors=[ow // vec, vec])
            sch.reorder(*spatial[:3], xo, *reds, xi)
            sch.vectorize(xi)
        _try(do_vec, f"vectorize {block_name} width by {vec}", verbose)
    return loops


def schedule_conv(sch, ow, oc=None, inline_pad=False, verbose=False):
    if inline_pad:
        # Folds the zero-padding into the convolution as a select.  Avoids the
        # padded copy (and so any workspace allocation), but puts a compare+blend
        # in the innermost loop and blocks clean vectorisation: measured 3.0-4.5x
        # SLOWER than materialising the pad on every shape in this model
        # (11.6 ms vs 3.0 ms weighted by firings).  Opt-in only.
        _try(lambda: sch.compute_inline(get_block(sch, "pad_temp")), "inline pad", verbose)

    # Fold the bias into the reduction's initial value.  Besides saving a pass
    # over the output, this removes the conv2d_nchw intermediate entirely, so the
    # kernel makes no TVMBackendAllocWorkspace call — worth caring about here,
    # because that hook is only populated when libtvm_runtime is loaded, and
    # because an allocator call per firing is exactly what this runtime does not
    # want.  Verified numerically by --verify.
    fused = _try(lambda: sch.fuse_reduction_epilogue(get_block(sch, "conv2d_nchw"),
                                                    get_block(sch, "out")),
                 "fuse bias into reduction", verbose)

    # Register blocking.  Vectorising the output width alone leaves ONE
    # accumulator register with a loop-carried dependency over rc*ry*rx, so the
    # inner loop runs at FMA *latency* instead of throughput — measured 3-4x off,
    # and the gap grows with input-channel count (2.2x at ic=3, 12.4x at ic=64
    # against oneDNN).  Unrolling the output-channel loop (and the width loop
    # when there is room) gives several independent accumulator chains, which is
    # what oneDNN's JIT microkernels do.
    blocked = False
    try:
        blk = get_block(sch, "conv2d_nchw")
        loops = sch.get_loops(blk)
    except Exception:
        loops = None

    if loops and len(loops) == 7 and oc:
        n, ff, yy, xx, rc, ry, rx = loops
        vec = vec_factor(ow)
        ffu = 4 if oc % 4 == 0 else (2 if oc % 2 == 0 else 1)
        if vec and ffu > 1:
            wu = 2 if (ow // vec) % 2 == 0 else 1

            def do_block():
                ffo, ffi = sch.split(ff, factors=[oc // ffu, ffu])
                if wu > 1:
                    xo, xu, xi = sch.split(xx, factors=[ow // (vec * wu), wu, vec])
                    sch.reorder(n, ffo, yy, xo, rc, ry, rx, ffi, xu, xi)
                    sch.vectorize(xi)
                    sch.unroll(xu)
                else:
                    xo, xi = sch.split(xx, factors=[ow // vec, vec])
                    sch.reorder(n, ffo, yy, xo, rc, ry, rx, ffi, xi)
                    sch.vectorize(xi)
                sch.unroll(ffi)
                sch.unroll(rx)
            blocked = _try(do_block,
                           f"register-block ff x{ffu} width x{wu} vec {vec}", verbose)

    if not blocked:
        # Fall back to plain width vectorisation (correct, just latency-bound).
        loops = schedule_spatial_reduction(sch, "conv2d_nchw", ow, verbose)
        if loops and len(loops) == 7:
            _try(lambda: sch.unroll(loops[6]), "unroll kernel-w", verbose)
    if not fused:
        schedule_elemwise(sch, "out", verbose)


def schedule_elemwise(sch, block_name, verbose=False):
    try:
        blk = get_block(sch, block_name)
    except Exception:
        return
    loops = sch.get_loops(blk)
    if not loops:
        return

    def do_vec():
        _, inner = sch.split(loops[-1], factors=[None, 8])
        sch.vectorize(inner)
    _try(do_vec, f"vectorize {block_name}", verbose)


def schedule_matmul(sch, n_extent, verbose=False):
    try:
        blk = get_block(sch, "C")
    except Exception:
        return
    loops = sch.get_loops(blk)
    if len(loops) != 3:
        return
    i, j, rk = loops
    vec = vec_factor(n_extent) if isinstance(n_extent, int) else 0
    if vec:
        def do_vec():
            jo, ji = sch.split(j, factors=[n_extent // vec, vec])
            sch.reorder(i, jo, rk, ji)
            sch.vectorize(ji)
        _try(do_vec, "vectorize N", verbose)


def schedule_gemm(sch, n_extent, verbose=False):
    """schedule_matmul plus folding the bias-add ("Y") into the reduction
    ("C"); fuse_reduction_epilogue keeps the merged block named "C" (as
    schedule_conv already relies on for conv2d_nchw/out), so schedule_matmul
    still finds it. Graceful fallback: if fusion fails, vectorize both stages
    separately -- still correct, just one extra pass over the output."""
    fused = _try(lambda: sch.fuse_reduction_epilogue(get_block(sch, "C"), get_block(sch, "Y")),
                 "fuse bias into gemm reduction", verbose)
    schedule_matmul(sch, n_extent, verbose)
    if not fused:
        schedule_elemwise(sch, "Y", verbose)


# ---------------------------------------------------------------------------
# Shape enumeration.
# ---------------------------------------------------------------------------
def conv_out(size, pad_a, pad_b, k, dil, stride):
    return (size + pad_a + pad_b - (dil * (k - 1) + 1)) // stride + 1


# The dimension the PiSDF graph splits across firings, per manifest category.
# MUST agree with model_codegen._TVM_GRAIN_KEY in the converter: if the two
# disagree, the runtime asks for a kernel name the library does not contain and
# the actor silently falls back to the reference C implementation.
GRAIN_AXIS = {
    "conv": "oc", "conv2d": "oc",
    "conv_relu": "oc", "conv_add_relu": "oc", "gemm_bias_sigmoid": "m",
    "pool": "c",  "maxpool": "c",
    "gemm": "m",  "gemm_bias": "m",
}


def dedup_shapes(items):
    seen, out = set(), []
    for it in items:
        key = tuple(sorted(it.items()))
        if key not in seen:
            seen.add(key)
            out.append(it)
    return out


def expand_grains(shapes_by_cat: dict, grains) -> dict:
    """Cross every shape with the grain divisors, keeping the ungrained shape.

    A firing computes total/G units of the split axis, where G is the largest
    power of two <= TargetParallelism, capped at the axis extent (see the
    grain_ch_* derived params in generated/spider2-application_graph.cpp). One
    library therefore covers every TargetParallelism in `grains` at once, which
    is the point: tuning is expensive, so a model gets ONE .so good for all of
    its grain configurations.

    Safe to apply to shapes that are already split (e.g. a converter manifest
    generated in hierarchical mode, which enumerates divisors itself): dividing
    an already-divided extent can only produce another divisor of the original,
    and the dedupe collapses the duplicates.
    """
    out = {}
    for cat, items in shapes_by_cat.items():
        axis = GRAIN_AXIS.get(cat)
        expanded = []
        for it in items:
            expanded.append(it)                 # always keep the shape as given
            if axis is None or axis not in it:
                continue
            total = it[axis]
            for g in grains:
                g_eff = min(g, total)
                if g_eff >= 1 and total % g_eff == 0:
                    expanded.append({**it, axis: total // g_eff})
        out[cat] = dedup_shapes(expanded)
    return out


def merge_shapes(*sources: dict) -> dict:
    """Union of several {category: [shape, ...]} dicts, deduplicated."""
    merged: dict = {}
    for src in sources:
        for cat, items in (src or {}).items():
            merged.setdefault(cat, []).extend(items)
    return {cat: dedup_shapes(items) for cat, items in merged.items()}


def resnet_cifar_shapes(blocks_per_stage=5, num_classes=10, in_hw=32,
                        stage_ch=(16, 32, 64), in_ch=3) -> dict:
    """Ungrained conv/pool/gemm shapes for a CIFAR ResNet (basic blocks).

    blocks_per_stage 5 -> ResNet-32, 18 -> ResNet-110. num_classes only moves
    the classifier GEMM, so CIFAR-10 and CIFAR-100 share every convolution.
    """
    convs, pools, gemms = [], [], []

    def add_conv(oc, ic, sh, ih):
        oh = conv_out(ih, 1, 1, 3, 1, sh)
        convs.append(dict(oc=oc, ic=ic, kh=3, kw=3, sh=sh, sw=sh, dh=1, dw=1,
                          ih=ih, iw=ih, pt=1, pl=1, pb=1, pr=1, oh=oh, ow=oh))

    add_conv(stage_ch[0], in_ch, 1, in_hw)          # stem

    hw = in_hw
    prev = stage_ch[0]
    for si, ch in enumerate(stage_ch):
        for bi in range(blocks_per_stage):
            stride = 2 if (si > 0 and bi == 0) else 1
            ih = hw
            add_conv(ch, prev if bi == 0 else ch, stride, ih)
            if stride == 2:
                hw = ih // 2
                # option-A shortcut: spatial subsample of the skip path
                for ph, pw in ((1, 1), (2, 2)):
                    for cip in (0, 1):
                        pools.append(dict(c=prev, ih=ih, iw=ih, ph=ph, pw=pw,
                                          sh=2, sw=2, pt=0, pl=0, pb=0, pr=0,
                                          oh=ih // 2, ow=ih // 2, cip=cip))
            add_conv(ch, ch, 1, hw)                 # second conv of the block
            prev = ch

    gemms.append(dict(m=1, k=stage_ch[-1], n=num_classes))
    return {"conv": dedup_shapes(convs), "pool": dedup_shapes(pools),
            "gemm": dedup_shapes(gemms)}


# One entry per model/dataset combination. ResNet-101/ImageNet is deliberately
# absent: its bottleneck topology has two stride conventions in the wild (v1
# strides the first 1x1, v1.5 the 3x3) and guessing wrong yields a library that
# silently misses every conv in the model. Drive that one from the converter's
# --shapes-json manifest, which reads the real ONNX.
MODEL_PRESETS = {
    "r32_c10":   dict(blocks_per_stage=5,  num_classes=10),
    "r32_c100":  dict(blocks_per_stage=5,  num_classes=100),
    "r110_c10":  dict(blocks_per_stage=18, num_classes=10),
    "r110_c100": dict(blocks_per_stage=18, num_classes=100),
}


# ---------------------------------------------------------------------------
# NumPy references for --verify.
# ---------------------------------------------------------------------------
def run_kernel(fn, inputs, out):
    """Call a compiled kernel on NumPy arrays and return its output as NumPy."""
    nds = [make_tensor(x) for x in inputs] + [make_tensor(out)]
    fn(*nds)
    return nds[-1].numpy()


def np_conv2d_bias(src, wgt, bias, sh, sw, dh, dw, pt, pl, pb, pr, oh, ow):
    _, ic, ih, iw = src.shape
    oc, _, kh, kw = wgt.shape
    padded = np.zeros((ic, ih + pt + pb, iw + pl + pr), dtype=np.float32)
    padded[:, pt:pt + ih, pl:pl + iw] = src[0]
    cols = np.empty((ic * kh * kw, oh * ow), dtype=np.float32)
    idx = 0
    for c in range(ic):
        for ky in range(kh):
            for kx in range(kw):
                patch = padded[c, ky * dh: ky * dh + (oh - 1) * sh + 1: sh,
                                  kx * dw: kx * dw + (ow - 1) * sw + 1: sw]
                cols[idx] = patch.reshape(-1)
                idx += 1
    out = wgt.reshape(oc, -1) @ cols
    return (out + bias[:, None]).reshape(1, oc, oh, ow)


def np_conv2d(src, wgt, sh, sw, dh, dw, pt, pl, pb, pr, oh, ow):
    _, ic, ih, iw = src.shape
    oc, _, kh, kw = wgt.shape
    padded = np.zeros((ic, ih + pt + pb, iw + pl + pr), dtype=np.float32)
    padded[:, pt:pt + ih, pl:pl + iw] = src[0]
    cols = np.empty((ic * kh * kw, oh * ow), dtype=np.float32)
    idx = 0
    for c in range(ic):
        for ky in range(kh):
            for kx in range(kw):
                patch = padded[c, ky * dh: ky * dh + (oh - 1) * sh + 1: sh,
                                  kx * dw: kx * dw + (ow - 1) * sw + 1: sw]
                cols[idx] = patch.reshape(-1)
                idx += 1
    out = wgt.reshape(oc, -1) @ cols
    return out.reshape(1, oc, oh, ow)


def np_maxpool2d(src, ph, pw, sh, sw, pt, pl, pb, pr, oh, ow):
    _, c, ih, iw = src.shape
    padded = np.full((c, ih + pt + pb, iw + pl + pr), -np.inf, dtype=np.float32)
    padded[:, pt:pt + ih, pl:pl + iw] = src[0]
    out = np.zeros((1, c, oh, ow), dtype=np.float32)
    for y in range(oh):
        for x in range(ow):
            win = padded[:, y * sh:y * sh + ph, x * sw:x * sw + pw]
            out[0, :, y, x] = win.max(axis=(1, 2))
    return out


def np_avgpool2d(src, ph, pw, sh, sw, pt, pl, pb, pr, oh, ow, cip):
    _, c, ih, iw = src.shape
    padded = np.zeros((c, ih + pt + pb, iw + pl + pr), dtype=np.float32)
    padded[:, pt:pt + ih, pl:pl + iw] = src[0]
    mask = np.zeros((ih + pt + pb, iw + pl + pr), dtype=np.float32)
    mask[pt:pt + ih, pl:pl + iw] = 1.0
    out = np.zeros((1, c, oh, ow), dtype=np.float32)
    for y in range(oh):
        for x in range(ow):
            win = padded[:, y * sh:y * sh + ph, x * sw:x * sw + pw]
            if cip:
                denom = float(ph * pw)
            else:
                denom = max(float(mask[y * sh:y * sh + ph, x * sw:x * sw + pw].sum()), 1.0)
            out[0, :, y, x] = win.sum(axis=(1, 2)) / denom
    return out


# ---------------------------------------------------------------------------
# Assembly.
# ---------------------------------------------------------------------------
class KernelSet:
    """Collects scheduled PrimFuncs plus a verification closure for each."""

    def __init__(self, target, tune=False, work_dir=None, trials=64, verbose=False,
                 buffer_align=4, tune_reuse=False):
        self.target = target
        self.buffer_align = buffer_align
        self.tune = tune
        self.tune_reuse = tune_reuse
        self.work_dir = work_dir
        self.trials = trials
        self.verbose = verbose
        self.funcs = {}
        self.checks = {}

    def add(self, name, tensors, sched=None, check=None, tunable=True):
        if name in self.funcs:
            return
        prim = te.create_prim_func(tensors)
        raw_mod = tvm.IRModule({"main": prim})

        # Scheduling tiers, tried in order:
        #   1. auto-tune the RAW, unscheduled compute (meta_schedule's own
        #      post-order-apply space generation searches tiling/vectorize/
        #      unroll/parallel choices from scratch — no hand-written
        #      schedule required; this is the "as optimized as possible with
        #      no manual-schedule effort" default when --tune is passed).
        #   2. the hand-written schedule (schedule_conv/schedule_matmul/...),
        #      used when --tune is off (fast local iteration) or when tuning
        #      is unavailable/fails (graceful fallback, never a hard error).
        mod = None
        if self.tune and tunable:
            mod = self._tune(name, raw_mod)
        if mod is None:
            mod = raw_mod
            if sched is not None:
                sch = _Schedule(mod)
                sched(sch)
                mod = sch.mod

        func = relax_entry_alignment(mod["main"], self.buffer_align, self.verbose)
        # create_prim_func already sets the noalias attr under the name this TVM
        # version uses; only the exported symbol has to be added.
        self.funcs[name] = func.with_attr("global_symbol", name)
        if check is not None:
            self.checks[name] = check

    def _tune(self, name, mod):
        """Auto-tune `mod` (expected: raw, unscheduled TE compute) with
        meta_schedule. Returns the tuned IRModule, or None if meta_schedule
        is unavailable or the search failed — callers fall back to the
        manual schedule tier in that case, never raise."""
        ms = None
        if hasattr(tvm, "s_tir") and hasattr(tvm.s_tir, "meta_schedule"):
            ms = tvm.s_tir.meta_schedule
        else:  # pragma: no cover - older TVM
            try:
                from tvm import meta_schedule as ms
            except ImportError:
                ms = None
        if ms is None:
            print(f"    [tune] meta_schedule unavailable, falling back to manual schedule for {name}")
            return None
        work_dir = os.path.join(self.work_dir or "tvm_tuning", name)
        os.makedirs(work_dir, exist_ok=True)
        try:
            # --tune-reuse: a kernel whose work_dir already holds tuning records is
            # compiled straight from them instead of being searched again. This is
            # what makes a big tuning run resumable (a SLURM wall-clock limit no
            # longer throws away everything) and shardable (array tasks tune
            # disjoint subsets into per-kernel dirs, one assembly pass links them
            # into a single .so). A kernel with no records still gets tuned here,
            # so an incomplete shard set is self-healing rather than fatal.
            db = self._reuse_db(ms, work_dir) if self.tune_reuse else None
            if db is not None:
                print(f"    [tune] {name}: reusing {len(db.get_all_tuning_records())} "
                      f"record(s) from {work_dir}")
            else:
                db = ms.tir_integration.tune_tir(
                    mod=mod["main"], target=self.target, work_dir=work_dir,
                    max_trials_global=self.trials)
            sch = ms.tir_integration.compile_tir(db, mod["main"], self.target)
            if sch is None:
                raise RuntimeError("no valid schedule found")
            return sch.mod
        except Exception as exc:  # noqa: BLE001
            print(f"    [tune] {name}: tuning failed, falling back to manual schedule ({exc})")
            return None

    @staticmethod
    def _reuse_db(ms, work_dir):
        """Open the JSON database a previous tune_tir left in `work_dir`.

        Returns None when there is nothing usable there, which the caller reads as
        "tune this one now". Never raises: a corrupt or half-written database (a
        task killed mid-flush) must degrade to re-tuning, not abort the build."""
        record = os.path.join(work_dir, "database_tuning_record.json")
        workload = os.path.join(work_dir, "database_workload.json")
        if not (os.path.getsize(record) if os.path.exists(record) else 0):
            return None
        if not os.path.exists(workload):
            return None
        try:
            db = ms.database.JSONDatabase(work_dir=work_dir, allow_missing=False)
            return db if db.get_all_tuning_records() else None
        except Exception:  # noqa: BLE001
            return None

    def build(self):
        mod = tvm.IRModule()
        for name, func in self.funcs.items():
            mod[name] = func
        return build_module(mod, self.target)


def populate(ks, convs, pools, gemms, convs2d=None, maxpools=None, gemms_bias=None,
             inline_pad=True, verbose=False):
    convs2d = convs2d or []
    maxpools = maxpools or []
    gemms_bias = gemms_bias or []

    for s in convs:
        name = name_conv2d_bias(s["oc"], s["ic"], s["kh"], s["kw"], s["sh"], s["sw"],
                                s["dh"], s["dw"], s["ih"], s["iw"],
                                s["pt"], s["pl"], s["pb"], s["pr"], s["oh"], s["ow"])
        tensors = te_conv2d_bias(s["oc"], s["ic"], s["kh"], s["kw"], s["sh"], s["sw"],
                                 s["dh"], s["dw"], s["ih"], s["iw"],
                                 s["pt"], s["pl"], s["pb"], s["pr"], s["oh"], s["ow"])

        def check(fn, s=s):
            rng = np.random.default_rng(0)
            src = rng.standard_normal((1, s["ic"], s["ih"], s["iw"]), dtype=np.float32)
            wgt = rng.standard_normal((s["oc"], s["ic"], s["kh"], s["kw"]), dtype=np.float32)
            bias = rng.standard_normal((s["oc"],), dtype=np.float32)
            ref = np_conv2d_bias(src, wgt, bias, s["sh"], s["sw"], s["dh"], s["dw"],
                                 s["pt"], s["pl"], s["pb"], s["pr"], s["oh"], s["ow"])
            return ref, run_kernel(fn, [src, wgt, bias], np.zeros_like(ref))

        ks.add(name, tensors,
               sched=lambda sch, ow=s["ow"], oc=s["oc"]: schedule_conv(
                   sch, ow, oc, inline_pad, verbose),
               check=check)

    for s in pools:
        name = name_avgpool2d(s["c"], s["ih"], s["iw"], s["ph"], s["pw"], s["sh"], s["sw"],
                              s["pt"], s["pl"], s["pb"], s["pr"], s["oh"], s["ow"], s["cip"])
        tensors = te_avgpool2d(s["c"], s["ih"], s["iw"], s["ph"], s["pw"], s["sh"], s["sw"],
                               s["pt"], s["pl"], s["pb"], s["pr"], s["oh"], s["ow"], s["cip"])

        def check(fn, s=s):
            rng = np.random.default_rng(1)
            src = rng.standard_normal((1, s["c"], s["ih"], s["iw"]), dtype=np.float32)
            ref = np_avgpool2d(src, s["ph"], s["pw"], s["sh"], s["sw"],
                               s["pt"], s["pl"], s["pb"], s["pr"], s["oh"], s["ow"], s["cip"])
            return ref, run_kernel(fn, [src], np.zeros_like(ref))

        ks.add(name, tensors,
               sched=lambda sch, ow=s["ow"]: (
                   _try(lambda: sch.compute_inline(get_block(sch, "pad")), "inline pad", verbose),
                   schedule_spatial_reduction(sch, "out", ow, verbose)),
               check=check)

    for s in gemms:
        name = name_matmul(s["m"], s["k"], s["n"])
        tensors = te_matmul(s["m"], s["k"], s["n"])

        def check(fn, s=s):
            rng = np.random.default_rng(2)
            a = rng.standard_normal((s["m"], s["k"]), dtype=np.float32)
            b = rng.standard_normal((s["k"], s["n"]), dtype=np.float32)
            ref = (a @ b).astype(np.float32)
            return ref, run_kernel(fn, [a, b], np.zeros_like(ref))

        ks.add(name, tensors, sched=lambda sch, n=s["n"]: schedule_matmul(sch, n, verbose),
               check=check)

    for s in convs2d:
        name = name_conv2d(s["oc"], s["ic"], s["kh"], s["kw"], s["sh"], s["sw"],
                           s["dh"], s["dw"], s["ih"], s["iw"],
                           s["pt"], s["pl"], s["pb"], s["pr"], s["oh"], s["ow"])
        tensors = te_conv2d(s["oc"], s["ic"], s["kh"], s["kw"], s["sh"], s["sw"],
                            s["dh"], s["dw"], s["ih"], s["iw"],
                            s["pt"], s["pl"], s["pb"], s["pr"], s["oh"], s["ow"])

        def check(fn, s=s):
            rng = np.random.default_rng(7)
            src = rng.standard_normal((1, s["ic"], s["ih"], s["iw"]), dtype=np.float32)
            wgt = rng.standard_normal((s["oc"], s["ic"], s["kh"], s["kw"]), dtype=np.float32)
            ref = np_conv2d(src, wgt, s["sh"], s["sw"], s["dh"], s["dw"],
                            s["pt"], s["pl"], s["pb"], s["pr"], s["oh"], s["ow"])
            return ref, run_kernel(fn, [src, wgt], np.zeros_like(ref))

        ks.add(name, tensors,
               sched=lambda sch, ow=s["ow"], oc=s["oc"]: schedule_conv(
                   sch, ow, oc, inline_pad, verbose),
               check=check)

    for s in maxpools:
        name = name_maxpool2d(s["c"], s["ih"], s["iw"], s["ph"], s["pw"], s["sh"], s["sw"],
                              s["pt"], s["pl"], s["pb"], s["pr"], s["oh"], s["ow"])
        tensors = te_maxpool2d(s["c"], s["ih"], s["iw"], s["ph"], s["pw"], s["sh"], s["sw"],
                               s["pt"], s["pl"], s["pb"], s["pr"], s["oh"], s["ow"])

        def check(fn, s=s):
            rng = np.random.default_rng(8)
            src = rng.standard_normal((1, s["c"], s["ih"], s["iw"]), dtype=np.float32)
            ref = np_maxpool2d(src, s["ph"], s["pw"], s["sh"], s["sw"],
                               s["pt"], s["pl"], s["pb"], s["pr"], s["oh"], s["ow"])
            return ref, run_kernel(fn, [src], np.zeros_like(ref))

        ks.add(name, tensors,
               sched=lambda sch, ow=s["ow"]: (
                   _try(lambda: sch.compute_inline(get_block(sch, "pad")), "inline pad", verbose),
                   schedule_spatial_reduction(sch, "out", ow, verbose)),
               check=check)

    for s in gemms_bias:
        name = name_gemm(s["m"], s["k"], s["n"])
        tensors = te_gemm(s["m"], s["k"], s["n"])

        def check(fn, s=s):
            rng = np.random.default_rng(9)
            a = rng.standard_normal((s["m"], s["k"]), dtype=np.float32)
            b = rng.standard_normal((s["k"], s["n"]), dtype=np.float32)
            bias = rng.standard_normal((s["n"],), dtype=np.float32)
            ref = (a @ b + bias[None, :]).astype(np.float32)
            return ref, run_kernel(fn, [a, b, bias], np.zeros_like(ref))

        ks.add(name, tensors, sched=lambda sch, n=s["n"]: schedule_gemm(sch, n, verbose),
               check=check)

    # --- shape-generic kernels -------------------------------------------------
    # Verified at one representative size; the extents are symbolic, so any size
    # the model uses runs the same compiled code.
    def check_relu(fn):
        a = np.random.default_rng(3).standard_normal((4096,), dtype=np.float32)
        ref = np.maximum(a, 0.0)
        return ref, run_kernel(fn, [a], np.zeros_like(ref))

    def check_sigmoid(fn):
        a = np.random.default_rng(10).standard_normal((4096,), dtype=np.float32)
        ref = (1.0 / (1.0 + np.exp(-a))).astype(np.float32)
        return ref, run_kernel(fn, [a], np.zeros_like(ref))

    def check_add(fn):
        rng = np.random.default_rng(4)
        a = rng.standard_normal((4096,), dtype=np.float32)
        b = rng.standard_normal((4096,), dtype=np.float32)
        ref = a + b
        return ref, run_kernel(fn, [a, b], np.zeros_like(ref))

    def check_gap(fn):
        a = np.random.default_rng(5).standard_normal((64, 64), dtype=np.float32)
        ref = a.mean(axis=1).astype(np.float32)
        return ref, run_kernel(fn, [a], np.zeros_like(ref))

    def check_mm(fn):
        rng = np.random.default_rng(6)
        a = rng.standard_normal((1, 64), dtype=np.float32)
        b = rng.standard_normal((64, 10), dtype=np.float32)
        ref = (a @ b).astype(np.float32)
        return ref, run_kernel(fn, [a, b], np.zeros_like(ref))

    # The shape-generic kernels take their extents from the DLTensor at call time,
    # so meta_schedule has no concrete loop bounds to search over and every tune
    # attempt fails after ~9 s ("no valid schedule found"). Skip the search and go
    # straight to the manual schedule: it saves ~45 s on EVERY --tune invocation,
    # which matters once tuning is sharded across many of them.
    ks.add("relu_dyn", te_relu_dyn(), tunable=False,
           sched=lambda sch: schedule_elemwise(sch, "compute", verbose), check=check_relu)
    ks.add("sigmoid_dyn", te_sigmoid_dyn(), tunable=False,
           sched=lambda sch: schedule_elemwise(sch, "compute", verbose), check=check_sigmoid)
    ks.add("add_same_dyn", te_add_same_dyn(), tunable=False,
           sched=lambda sch: schedule_elemwise(sch, "out", verbose), check=check_add)
    ks.add("global_avgpool_dyn", te_global_avgpool_dyn(), tunable=False, check=check_gap)
    ks.add("matmul_dyn", te_matmul_dyn(), tunable=False, check=check_mm)


def populate_fused(ks, shapes_by_cat, inline_pad=True, verbose=False):
    """Kernels for the Nimble-style fused ops (manifest categories conv_relu,
    conv_add_relu, gemm_bias_sigmoid). Kept apart from populate() so the
    unfused kernel set is byte-for-byte unchanged."""
    def conv_args(s):
        return (s["oc"], s["ic"], s["kh"], s["kw"], s["sh"], s["sw"], s["dh"], s["dw"],
                s["ih"], s["iw"], s["pt"], s["pl"], s["pb"], s["pr"], s["oh"], s["ow"])

    for cat, residual, namer in (("conv_relu", False, name_conv2d_bias_relu),
                                 ("conv_add_relu", True, name_conv2d_bias_add_relu)):
        for s in shapes_by_cat.get(cat, []):
            tensors = te_conv2d_bias_post(*conv_args(s), residual=residual)

            def check(fn, s=s, residual=residual):
                rng = np.random.default_rng(11)
                src = rng.standard_normal((1, s["ic"], s["ih"], s["iw"]), dtype=np.float32)
                wgt = rng.standard_normal((s["oc"], s["ic"], s["kh"], s["kw"]), dtype=np.float32)
                bias = rng.standard_normal((s["oc"],), dtype=np.float32)
                ref = np_conv2d_bias(src, wgt, bias, s["sh"], s["sw"], s["dh"], s["dw"],
                                     s["pt"], s["pl"], s["pb"], s["pr"], s["oh"], s["ow"])
                ins = [src, wgt, bias]
                if residual:
                    z = rng.standard_normal(ref.shape, dtype=np.float32)
                    ref = ref + z
                    ins.append(z)
                ref = np.maximum(ref, 0.0).astype(np.float32)
                return ref, run_kernel(fn, ins, np.zeros_like(ref))

            def sched(sch, ow=s["ow"], oc=s["oc"]):
                schedule_conv(sch, ow, oc, inline_pad, verbose)
                schedule_elemwise(sch, "post", verbose)

            ks.add(namer(*conv_args(s)), tensors, sched=sched, check=check)

    for s in shapes_by_cat.get("gemm_bias_sigmoid", []):
        def check(fn, s=s):
            rng = np.random.default_rng(12)
            a = rng.standard_normal((s["m"], s["k"]), dtype=np.float32)
            b = rng.standard_normal((s["k"], s["n"]), dtype=np.float32)
            bias = rng.standard_normal((s["n"],), dtype=np.float32)
            ref = (1.0 / (1.0 + np.exp(-(a @ b + bias[None, :])))).astype(np.float32)
            return ref, run_kernel(fn, [a, b, bias], np.zeros_like(ref))

        def sched(sch, n=s["n"]):
            schedule_gemm(sch, n, verbose)
            schedule_elemwise(sch, "post", verbose)

        ks.add(name_gemm_sigmoid(s["m"], s["k"], s["n"]),
               te_gemm_sigmoid(s["m"], s["k"], s["n"]), sched=sched, check=check)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--output", default="r32_c10_tvm_kernels.so",
                    help="path of the shared library to write")
    ap.add_argument("--target", help='JSON target dict, e.g. \'{"kind":"llvm","mcpu":"x86-64-v3"}\'. '
                                     "Overrides --mcpu. TVM 0.25 dropped CLI-style target strings.")
    ap.add_argument("--mcpu", help="LLVM -mcpu for the default llvm target (e.g. x86-64-v3 for "
                                   "AVX2, x86-64-v4 for AVX-512). Strongly recommended: without "
                                   "it LLVM targets generic x86-64 and emits SSE2 only.")
    ap.add_argument("--grains", default="1,2,4,8",
                    help="comma-separated channel-grain divisors (default: %(default)s). "
                         "A grain of G means a firing computes out_ch/G channels; the "
                         "graph picks the largest power of two <= TargetParallelism, so "
                         "this set is exactly the TargetParallelism values one library "
                         "covers. Applied to preset AND --shapes-json shapes alike.")
    ap.add_argument("--target-parallelism", type=int,
                    help="emit only the grains a given TargetParallelism selects "
                         "(largest power of two <= N); smaller library, faster build")
    ap.add_argument("--model", choices=sorted(MODEL_PRESETS),
                    help="model/dataset preset to derive shapes from. Combines with "
                         "--shapes-json rather than overriding it. ResNet-101/ImageNet "
                         "has no preset (ambiguous bottleneck stride convention) — use "
                         "--shapes-json from the converter for that one.")
    ap.add_argument("--blocks-per-stage", type=int,
                    help="override the preset's basic blocks per stage "
                         "(5 -> ResNet-32, 18 -> ResNet-110)")
    ap.add_argument("--num-classes", type=int,
                    help="override the preset's classifier width (10 -> CIFAR-10, "
                         "100 -> CIFAR-100). Only moves the final GEMM.")
    ap.add_argument("--shapes-json",
                    help="JSON file with explicit {'conv': [...], 'pool': [...], "
                         "'gemm': [...], 'conv2d': [...], 'maxpool': [...], "
                         "'gemm_bias': [...]} shape dicts; replaces the derived "
                         "topology. The first three are the ResNet-32/CIFAR-10 "
                         "ops (conv2d_bias, avgpool2d, matmul); the last three "
                         "are conv2d-without-bias, maxpool2d, and ONNX Gemm "
                         "(alpha=1/beta=1/no-transpose only) -- present for "
                         "other models, e.g. mnist-12.onnx")
    ap.add_argument("--manifest", help="write the emitted kernel names to this JSON file")
    ap.add_argument("--list", action="store_true", help="print kernel names and exit")
    ap.add_argument("--verify", action="store_true",
                    help="run every kernel against a NumPy reference before exporting")
    ap.add_argument("--tolerance", type=float, default=1e-4,
                    help="max RELATIVE error (vs max|reference|) a kernel may show "
                         "against the NumPy reference (default: %(default)s). Relative, "
                         "not absolute: float32 accumulation error scales with the "
                         "reduction depth, which spans 27 to 18432 MACs across these "
                         "models.")
    ap.add_argument("--buffer-align", type=int, default=4,
                    help="alignment (bytes) declared for the kernels' entry buffers "
                         "(default: %(default)s). TVM's own default of 64 makes the "
                         "backend emit aligned vector moves, which fault on Spider2 "
                         "FIFO pointers (aligned to 8). Set 64 only if you have "
                         "guaranteed 64-byte-aligned FIFOs.")
    ap.add_argument("--num-cores", type=int,
                    help="physical core count declared on the llvm target. Required by "
                         "meta_schedule: without it --tune fails on every kernel and "
                         "silently falls back to the manual schedules. Defaults to the "
                         "detected physical core count; ignored if --target already "
                         "sets num-cores.")
    ap.add_argument("--inline-pad", action="store_true",
                    help="fold the conv zero-padding into the convolution as a select "
                         "instead of materialising a padded copy. Avoids the workspace "
                         "allocation but measured 3-4.5x slower; opt-in only.")
    ap.add_argument("--tune", action="store_true",
                    help="autotune with meta_schedule (slow; falls back on failure)")
    ap.add_argument("--tune-trials", type=int, default=64)
    ap.add_argument("--tune-dir", default="tvm_tuning")
    ap.add_argument("--tune-reuse", action="store_true",
                    help="with --tune, compile any kernel that already has tuning "
                         "records in --tune-dir from those records instead of "
                         "searching again. Makes a large tuning run resumable and "
                         "shardable; kernels with no records are still tuned.")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    if args.target:
        target = json.loads(args.target)
    else:
        target = {"kind": "llvm"}
        if args.mcpu:
            target["mcpu"] = args.mcpu
        else:
            print("[gen] note: no --mcpu given, compiling for generic x86-64 (SSE2). "
                  "Pass --mcpu x86-64-v3 (AVX2) or similar for vectorised kernels.",
                  file=sys.stderr)

    # meta_schedule hard-requires num-cores on an llvm target; without it every
    # tune_tir call raises and _tune() quietly drops back to the manual schedule.
    if target.get("kind") == "llvm" and "num-cores" not in target:
        target["num-cores"] = args.num_cores or physical_core_count()

    # ---- shape sources -------------------------------------------------------
    # A preset and a manifest COMBINE rather than override: the manifest pins the
    # exact shapes a converted model asks for, and the preset (or the grain
    # expansion below) widens the library so one .so covers every grain config.
    if args.target_parallelism:
        tp = args.target_parallelism
        g = 1
        while g * 2 <= tp:
            g *= 2
        grains = [g]
        print(f"[gen] TargetParallelism={tp} -> grain divisor {g}", file=sys.stderr)
    else:
        grains = [int(x) for x in args.grains.split(",") if x.strip()]

    sources = []
    if args.model:
        preset = dict(MODEL_PRESETS[args.model])
        if args.blocks_per_stage is not None:
            preset["blocks_per_stage"] = args.blocks_per_stage
        if args.num_classes is not None:
            preset["num_classes"] = args.num_classes
        print(f"[gen] preset {args.model}: {preset}", file=sys.stderr)
        sources.append(resnet_cifar_shapes(**preset))
    if args.shapes_json:
        with open(args.shapes_json) as fh:
            sources.append(json.load(fh))
        print(f"[gen] manifest {args.shapes_json}", file=sys.stderr)
    if not sources:
        # Backwards compatible default: the ResNet-32/CIFAR-10 topology.
        preset = dict(MODEL_PRESETS["r32_c10"])
        if args.blocks_per_stage is not None:
            preset["blocks_per_stage"] = args.blocks_per_stage
        if args.num_classes is not None:
            preset["num_classes"] = args.num_classes
        sources.append(resnet_cifar_shapes(**preset))

    shapes = expand_grains(merge_shapes(*sources), grains)
    print(f"[gen] grains {grains} -> kernels cover TargetParallelism "
          f"{', '.join(str(g) for g in grains)}", file=sys.stderr)

    convs      = shapes.get("conv", [])
    pools      = shapes.get("pool", [])
    gemms      = shapes.get("gemm", [])
    convs2d    = shapes.get("conv2d", [])
    maxpools   = shapes.get("maxpool", [])
    gemms_bias = shapes.get("gemm_bias", [])

    ks = KernelSet(target, tune=args.tune, work_dir=args.tune_dir,
                   trials=args.tune_trials, verbose=args.verbose,
                   buffer_align=args.buffer_align, tune_reuse=args.tune_reuse)
    print(f"[gen] {len(convs)} conv, {len(pools)} pool, {len(gemms)} gemm, "
          f"{len(convs2d)} conv2d, {len(maxpools)} maxpool, {len(gemms_bias)} gemm_bias "
          f"shapes + 5 shape-generic kernels", file=sys.stderr)
    populate(ks, convs, pools, gemms, convs2d, maxpools, gemms_bias,
             inline_pad=args.inline_pad, verbose=args.verbose)
    n_fused = sum(len(shapes.get(c, [])) for c in ("conv_relu", "conv_add_relu",
                                                    "gemm_bias_sigmoid"))
    if n_fused:
        print(f"[gen] {n_fused} fused (Nimble-style) kernel shapes", file=sys.stderr)
    populate_fused(ks, shapes, inline_pad=args.inline_pad, verbose=args.verbose)

    names = sorted(ks.funcs)
    if args.list:
        for n in names:
            print(n)
        return 0

    print(f"[gen] compiling {len(names)} kernels for target {target} ...")
    lib = ks.build()

    if args.verify:
        failures = []
        for name in names:
            check = ks.checks.get(name)
            if check is None:
                continue
            ref, got = check(lib[name])
            err = float(np.max(np.abs(ref - got))) if ref.size else 0.0
            # Compare RELATIVE error. float32 accumulation error grows with the
            # reduction depth, so a fixed absolute bound cannot serve both a
            # CIFAR conv (ic=3, 27 MACs per output) and an ImageNet bottleneck
            # (ic=2048, 18k MACs, outputs ~100x larger): the same correct kernel
            # lands at 1e-6 on one and 7e-4 on the other. The reference sums in a
            # different order than the kernel, so exact agreement is not on offer.
            scale = float(np.max(np.abs(ref))) if ref.size else 0.0
            rel = err / scale if scale > 0 else err
            ok = rel <= args.tolerance
            if not ok:
                failures.append((name, err, rel))
            if args.verbose or not ok:
                print(f"    [{'ok' if ok else 'FAIL'}] {name}  "
                      f"max|err|={err:.3e} rel={rel:.3e}")
        if failures:
            print(f"[gen] {len(failures)} kernel(s) FAILED verification:", file=sys.stderr)
            for name, err, rel in failures:
                print(f"       {name}  max|err|={err:.3e} rel={rel:.3e}", file=sys.stderr)
            return 1
        print(f"[gen] verified {len(ks.checks)} kernels against NumPy "
              f"(relative tol {args.tolerance:g})")

    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)
    lib.export_library(args.output)
    print(f"[gen] wrote {args.output}")

    if args.manifest:
        with open(args.manifest, "w") as fh:
            json.dump({"library": os.path.abspath(args.output), "kernels": names},
                      fh, indent=2)
        print(f"[gen] wrote {args.manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
