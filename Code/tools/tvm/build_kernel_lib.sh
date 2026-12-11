#!/usr/bin/env bash
# build_kernel_lib.sh - the one entry point for TVM kernel work.
#
# Modes, all driven by gen_tvm_kernels.py. <family> is `cifar` (ResNet-32/110 on
# CIFAR-10/100) or `r101_imagenet`.
#
#   untuned <family>                compile the library without tuning (seconds for cifar)
#   split   <family> <nshards>      split the family's union manifest into shards
#   tune    <family> <shard-index>  tune ONE shard into the shared database
#   build   <family>                compile the whole family from the database
#
# The database is a directory of per-kernel meta_schedule work dirs. Tuning shards
# write into disjoint kernel dirs, so array tasks never touch the same files; the
# build pass then reads all of them with --tune-reuse and links one .so. A kernel
# with no records is tuned during build, so a lost shard costs time, not results.
#
# Env:
#   TVM_WORK    root for shards/, db/ and the finished .so   [$PWD/tvm-kernels]
#   MCPU        LLVM -mcpu                                   [x86-64-v3]
#   TRIALS      meta_schedule trials per kernel              [64]
#   NUM_CORES   cores meta_schedule assumes for the target   [1 - see below]
#   OUTDIR      where the finished .so lands                 [$TVM_WORK]
#
# TUNING MUST MEASURE SINGLE-THREADED - this is the one thing here you cannot
# change safely, and it is why TVM_NUM_THREADS=1 is exported below.
#
# meta_schedule's default CPU rule set includes ParallelizeVectorizeUnroll, which
# lowers to T.parallel loops on TVM's own thread pool. It fires regardless of the
# target's core count: measured, a tuned cifar library contains 28 real calls to
# __TVMBackendParallelLaunch at num-cores=1 (an untuned library has 0), so
# NUM_CORES is not a switch that turns this off.
#
# That turns out to be harmless at RUN time - verified end to end, a tuned library
# runs R32_C10_G4C2_STATIC_TVM to 9233/10000, byte-identical accuracy to untuned,
# no crash: the module loader patches the parallel-launch slot, and tvm_utils.h
# pins TVM_NUM_THREADS=1 so the pool has one worker and the loop body runs on the
# calling thread. Spider2 keeps its parallelism across actors, uncontended.
#
# What it would break is TUNING FIDELITY. Measure candidates with a full thread
# pool and the search crowns whichever schedule parallelised best, then the actor
# runs it on one thread. Exporting TVM_NUM_THREADS=1 here makes every measurement
# reflect how the kernel will actually execute, so the winner is the one that is
# genuinely fastest on one thread.
#
# NUM_CORES=1 is kept for the same reason: it describes one actor firing, which is
# the honest target description, and it makes the rule parallelise less eagerly.
set -euo pipefail

# Measure candidates the same way the actor will execute them: one thread.
export TVM_NUM_THREADS=1
export TVM_BIND_THREADS=0

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GEN="${GEN:-$HERE/gen_tvm_kernels.py}"
SPLIT="${SPLIT:-$HERE/split_shapes.py}"
SHAPES_DIR="${SHAPES_DIR:-$HERE/shapes}"
PYTHON="${PYTHON:-$HOME/tvm-env/bin/python}"

TVM_WORK="${TVM_WORK:-$PWD/tvm-kernels}"
MCPU="${MCPU:-x86-64-v3}"
TRIALS="${TRIALS:-64}"
NUM_CORES="${NUM_CORES:-1}"
OUTDIR="${OUTDIR:-$TVM_WORK}"

usage() { sed -n '2,20p' "$0"; exit "${1:-0}"; }
[[ $# -ge 2 ]] || usage 1

# Record how a library was built, next to it. run_bench.sbatch refuses to run
# against a library whose mcpu disagrees with the run's, because that mismatch is
# a silent 2-4x slowdown rather than an error - so the .meta must be written by
# whoever writes the .so, including the `untuned` escape hatch.
write_meta() {
    local out="$1" tuned="$2"
    cat > "${out%.so}.meta" <<EOF
family=$FAMILY
mcpu=$MCPU
trials=$TRIALS
num_cores=$NUM_CORES
buffer_align=4
tuned=$tuned
tuned_kernels=$(find "$DB_DIR" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | wc -l)
built_on=$(hostname)
built_at=$(date -Is)
EOF
}

MODE="$1"; FAMILY="$2"; shift 2

MANIFEST="$SHAPES_DIR/${FAMILY}_union_tvm_shapes.json"
[[ -f "$MANIFEST" ]] || { echo "ERROR: no manifest $MANIFEST" >&2; exit 1; }

SHARD_DIR="$TVM_WORK/shards/$FAMILY"
DB_DIR="$TVM_WORK/db/$FAMILY"
mkdir -p "$SHARD_DIR" "$DB_DIR" "$OUTDIR"

case "$MODE" in
  split)
    N="${1:?usage: split <family> <nshards>}"
    "$PYTHON" "$SPLIT" "$MANIFEST" -n "$N" -o "$SHARD_DIR"
    ;;

  tune)
    IDX="${1:?usage: tune <family> <shard-index>}"
    SHARD="$SHARD_DIR/$(printf 'shard_%03d.json' "$IDX")"
    [[ -f "$SHARD" ]] || { echo "ERROR: no shard $SHARD (run 'split' first)" >&2; exit 1; }

    # --tune-reuse makes a requeued/resumed task skip kernels this shard already
    # finished instead of searching them again from scratch.
    # The throwaway .so is a side effect; only the database matters here.
    "$PYTHON" "$GEN" \
        --shapes-json "$SHARD" \
        --grains 1 \
        --mcpu "$MCPU" \
        --num-cores "$NUM_CORES" \
        --tune --tune-reuse --tune-trials "$TRIALS" \
        --tune-dir "$DB_DIR" \
        -o "$SHARD_DIR/shard_$(printf '%03d' "$IDX").so"
    ;;

  build)
    OUT="$OUTDIR/${FAMILY}_tvm_kernels.so"
    # --verify runs every kernel against NumPy before export. Keep it: a mis-tuned
    # kernel is otherwise indistinguishable from an accuracy regression in the graph.
    "$PYTHON" "$GEN" \
        --shapes-json "$MANIFEST" \
        --grains 1 \
        --mcpu "$MCPU" \
        --num-cores "$NUM_CORES" \
        --tune --tune-reuse --tune-trials "$TRIALS" \
        --tune-dir "$DB_DIR" \
        --verify \
        --manifest "$OUTDIR/${FAMILY}_kernels.json" \
        -o "$OUT"
    write_meta "$OUT" 1
    echo "kernel library -> $OUT"
    ;;

  untuned)
    # Manual-schedule library with no tuning at all (~4 s for cifar).
    OUT="$OUTDIR/${FAMILY}_tvm_kernels.so"
    "$PYTHON" "$GEN" \
        --shapes-json "$MANIFEST" --grains 1 --mcpu "$MCPU" \
        --num-cores "$NUM_CORES" --verify \
        --manifest "$OUTDIR/${FAMILY}_kernels.json" -o "$OUT"
    write_meta "$OUT" 0
    echo "kernel library (UNTUNED) -> $OUT"
    ;;

  *) usage 1 ;;
esac
