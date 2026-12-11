#!/usr/bin/env bash
# run_config.sh - one point of the evaluation: PREESM code generation, build, run, profile.
#
# usage: run_config.sh <NETWORK> <MODE> <BACKEND> <G> <C>
#
#   NETWORK  R32_C10 | R32_C100 | R110_C10 | R110_C100 | R101_ImgNet
#   MODE     static | dynamic
#   BACKEND  oneDNN | TVM
#   G        TargetParallelism (granularity), 1 2 4 8 in the paper
#   C        number of cores of the Spider2 platform, 1 2 4 8 in the paper
#
# Environment:
#   PREESM_ECLIPSE      eclipse launcher of PREESM >= 3.21            (required)
#   SPIDER2_SOURCE_DIR  the Spider2 tree, built (see README)  (required)
#   TVM_KERNEL_LIB      TVM kernel library, BACKEND=TVM only          (required then)
#   TVM_PYTHON          python with TVM, BACKEND=TVM only             [~/tvm-env/bin/python]
#   WORK                output directory                              [<repo>/work]
#   ITERATIONS          images per run                                [10000 CIFAR, 50000 ImageNet]
#   KEEP_TRACE          1 = keep trace-dump.csv (can be several GB)   [0]
#
# Results in $WORK/runs/<NETWORK>_FUSED_G<G>C<C>_<MODE>_<1DNN|TVM>/:
#   run.log        what the actors print (accuracy, kept blocks), parsed by the profiler
#   profile.txt    profiler report         profile.json   same, machine readable
set -euo pipefail

[[ $# -eq 5 ]] || { sed -n '2,/^set /p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 1; }
NETWORK=$1; MODE=$2; BACKEND=$3; G=$4; C=$5

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORK="${WORK:-$ROOT/work}"
: "${PREESM_ECLIPSE:?set PREESM_ECLIPSE to the eclipse launcher of PREESM}"
: "${SPIDER2_SOURCE_DIR:?set SPIDER2_SOURCE_DIR to the built Spider2 tree}"

case "$BACKEND" in
  oneDNN) TAG=1DNN ;;
  TVM)    TAG=TVM; : "${TVM_KERNEL_LIB:?set TVM_KERNEL_LIB to the TVM kernel library (.so)}" ;;
  *) echo "BACKEND must be oneDNN or TVM" >&2; exit 1 ;;
esac

CONFIG="${NETWORK}_FUSED_G${G}C${C}_${MODE^^}"
GEN="$WORK/gen/$CONFIG"
BUILD="$WORK/build/${NETWORK}_${MODE}_${BACKEND}"
RUN="$WORK/runs/${CONFIG}_${TAG}"
mkdir -p "$WORK/gen" "$RUN"

# 1. Spider2 code from the PiSDF graph (+ weights mmap + trace dump + iteration count)
if [[ ! -f "$GEN/spider2-main.cpp" ]]; then
  python3 "$ROOT/Code/tools/codegen.py" --network "$NETWORK" --mode "$MODE" --G "$G" --C "$C" \
          --out "$GEN" ${ITERATIONS:+--iterations "$ITERATIONS"}
fi

# 2. Build (one build directory per network/mode/backend, reused across G and C)
CMAKE_ARGS=(-DNETWORK="$NETWORK" -DMODE="$MODE" -DKERNEL_BACKEND="$BACKEND" -DGENERATED_DIR="$GEN"
            -DSPIDER2_SOURCE_DIR="$SPIDER2_SOURCE_DIR" -DCMAKE_BUILD_TYPE=Release)
[[ -n "${TVM_PYTHON:-}" ]] && CMAKE_ARGS+=(-DTVM_PYTHON="$TVM_PYTHON")
cmake -S "$ROOT/Code" -B "$BUILD" "${CMAKE_ARGS[@]}" > "$RUN/cmake.log" 2>&1
cmake --build "$BUILD" -j "$(nproc)" > "$RUN/build.log" 2>&1

# 3. Run: Spider2 writes trace-dump.csv into the working directory
cd "$RUN"
rm -f trace-dump.csv
if [[ "$BACKEND" == TVM ]]; then export TVM_KERNEL_LIB; fi
"$BUILD/Release/dropBlock" > run.log 2> run.err
grep -a -E "image count|images =" run.log | tail -n 1

# 4. Profile the trace (first 10 iterations are warm-up)
python3 "$ROOT/Code/tools/profile_trace.py" trace-dump.csv --warmup 10 --json profile.json > profile.txt
[[ "${KEEP_TRACE:-0}" == 1 ]] || rm -f trace-dump.csv
echo "$CONFIG ($BACKEND): see $RUN/profile.txt"
