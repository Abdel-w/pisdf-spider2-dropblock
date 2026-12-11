#pragma once
#include <dnnl.hpp>
#include <omp.h>
#include <cstdlib>
#include <map>
#include <vector>
#include "../common/static_weights_range.h"
// ---------------------------------------------------------------------------
// Global engine / stream — created once per process.
// All generated actors share these.
// ---------------------------------------------------------------------------
namespace rt {

inline dnnl::engine& cpu_engine() {
    // Prevent oneDNN's internal OpenMP threads from conflicting with
    // PREESM's pthread-based parallelism (causes heap corruption in libgomp).
    static dnnl::engine eng = []() {
        omp_set_num_threads(1);
        return dnnl::engine(dnnl::engine::kind::cpu, 0);
    }();
    return eng;
}
inline dnnl::stream& cpu_stream() {
    // Each Spider thread needs its own stream — concurrent use of a
    // single dnnl::stream is undefined behavior.
    thread_local static dnnl::stream stm(cpu_engine());
    return stm;
}

// ---------------------------------------------------------------------------
// Reorder helper.
// Used at actor init time to convert weights from plain nchw/oihw
// into the optimal blocked format that oneDNN chose for the primitive.
// The returned memory object owns the reordered buffer.
// ---------------------------------------------------------------------------
inline dnnl::memory reorder_to_optimal(
    const void*               src_data,
    const dnnl::memory::desc& src_md,   // plain descriptor, e.g. oihw
    const dnnl::memory::desc& dst_md)   // descriptor returned by pd.weights_desc()
{
    auto& eng = cpu_engine();
    auto& stm = cpu_stream();

    auto src_mem = dnnl::memory(src_md, eng, const_cast<void*>(src_data));
    auto dst_mem = dnnl::memory(dst_md, eng);   // allocates internal buffer

    dnnl::reorder(src_mem, dst_mem).execute(stm, src_mem, dst_mem);
    stm.wait();

    return dst_mem;   // caller stores this; it owns its buffer
}

// ---------------------------------------------------------------------------
// Cached reorder.
// Same purpose as reorder_to_optimal(), but for callers that re-reorder the
// SAME (shape, format) pair on every firing because the source pointer keeps
// changing (e.g. Spider2's DELAYED execution policy reallocates FIFOs every
// iteration, so a weight buffer's address is not stable across iterations
// even though its shape and the reorder it needs never change).
//
// init() builds the reorder primitive and destination buffer ONCE, from
// shapes alone (no data pointer needed for either). execute() only rewraps
// the new source pointer (cheap: a handle, not a copy) and re-runs the
// already-built primitive — no primitive reconstruction, no re-allocation.
//
// execute() deliberately does NOT call stream::wait(): callers submit
// dependent work (e.g. a convolution reading dst()) to the SAME thread-local
// stream immediately after, and cpu_stream() is an in-order stream (default
// dnnl::stream flags), so ordering is already guaranteed. Callers must still
// wait() on the stream themselves before anything outside oneDNN reads the
// result, and before reusing this same CachedReorder for another firing.
// ---------------------------------------------------------------------------
struct CachedReorder {
    dnnl::reorder prim;
    dnnl::memory  dst_mem;
    dnnl::memory::desc src_md;
    bool ready = false;

    void init(const dnnl::memory::desc& src_plain_md, const dnnl::memory::desc& dst_optimal_md) {
        auto& eng = cpu_engine();
        src_md    = src_plain_md;
        dst_mem   = dnnl::memory(dst_optimal_md, eng);   // allocated once
        auto pd   = dnnl::reorder::primitive_desc(eng, src_plain_md, eng, dst_optimal_md);
        prim      = dnnl::reorder(pd);
        ready     = true;
    }

    dnnl::memory& execute(const void* src_data) {
        auto& stm    = cpu_stream();
        auto src_mem = dnnl::memory(src_md, cpu_engine(), const_cast<void*>(src_data));
        prim.execute(stm, src_mem, dst_mem);
        return dst_mem;
    }
};

// ---------------------------------------------------------------------------
// Wrap a raw pointer in a dnnl::memory without copying (zero-copy view).
// ---------------------------------------------------------------------------
inline dnnl::memory wrap(void* ptr, const dnnl::memory::desc& md) {
    return dnnl::memory(md, cpu_engine(), ptr);
}

// ---------------------------------------------------------------------------
// Cached reorder, OUTPUT direction.
//
// Mirror of CachedReorder for the other end of a primitive: here the SOURCE is
// the stable, library-chosen (usually blocked) buffer that the primitive writes
// into, and the DESTINATION is the plain-nchw Spider2 FIFO whose address moves
// between firings. So the blocked buffer is allocated once and the plain view is
// rewrapped per firing — the opposite of CachedReorder.
//
// Like CachedReorder::execute(), this does NOT wait() on the stream. The stream
// is in-order, so the reorder is correctly sequenced after the primitive that
// filled buffer(); the caller must wait() before anything outside oneDNN reads
// the FIFO.
// ---------------------------------------------------------------------------
struct CachedReorderOut {
    dnnl::reorder      prim;
    dnnl::memory       src_mem;   // blocked, allocated once
    dnnl::memory::desc dst_md;    // plain, rewrapped each firing
    bool ready = false;

    void init(const dnnl::memory::desc& src_blocked_md, const dnnl::memory::desc& dst_plain_md) {
        auto& eng = cpu_engine();
        src_mem   = dnnl::memory(src_blocked_md, eng);   // allocated once
        dst_md    = dst_plain_md;
        prim      = dnnl::reorder(dnnl::reorder::primitive_desc(eng, src_blocked_md, eng, dst_plain_md));
        ready     = true;
    }

    dnnl::memory& buffer() { return src_mem; }

    void execute(void* dst_data) {
        auto dst_mem = dnnl::memory(dst_md, cpu_engine(), dst_data);
        prim.execute(cpu_stream(), src_mem, dst_mem);
    }
};

// ---------------------------------------------------------------------------
// Convolution memory-format formulation.
//
// oneDNN picks its implementation from the memory descriptors it is HANDED, so
// what we ask for decides which kernel runs:
//
//   A  src=nchw dst=nchw wei=any  -> jit_uni_ncsp:conv+brg_conv_fwd:avx512_core
//   C  src=any  dst=any  wei=any  -> brg_conv_fwd:avx512_core
//
// Formulation A -- forcing plain nchw on BOTH src and dst -- is what selects
// oneDNN's "ncsp" (plain-NCHW) wrapper, and oneDNN 3.12.0/3.12.3 MISCOMPUTES on
// that path on AVX-512 for some R101/ImageNet shapes (8 of 32 configs; see the
// project notes). The miscompute never appears on AVX2, where the same request
// falls back to x64:gemm:jit.
//
// jit_uni_ncsp is internally "reorder ncsp->blocked, run brg_conv_fwd, reorder
// back". Formulation C asks for exactly that, but spells the two reorders out as
// separate, well-exercised reorder primitives, and so keeps AVX-512 instead of
// dropping the whole library to AVX2 (which costs ~38%).
//
// Measured on the probe (cln03, Xeon W-2145, oneDNN 3.12.0), the other two
// formulations tried are both worse and are not offered here:
//   B  src=nchw dst=nchw wei=oihw -> jit_uni_ncsp:conv+ref:any   (still ncsp, and
//                                                                 a ref kernel)
//   D  src=nchw dst=any  wei=any  -> x64:gemm:jit                (escapes ncsp,
//                                                                 but the old path)
//
// Selected by DROPBLOCK_CONV=A|C. THE DEFAULT IS NOW C, the fix; DROPBLOCK_CONV=A
// restores the historical behaviour for reproducing the bug.
//
// Measured on cln03 (Xeon W-2145, oneDNN 3.12.0), ten 25 s runs per formulation
// of R101_ImgNet_G8C8_STATIC (hpc/all/conv_form_repeat.sh):
//
//   A : 1 good / 9 bad, top-1 ranging 9.82% .. 76.36%
//   C : 10 good / 0 bad, top-1 ranging 79.17% .. 80.73%
//
// The failure is a PER-RUN coin flip, not a deterministic miscompute -- so a
// single run per arm proves nothing, and the original sweep (one run per config)
// almost certainly reported unlucky draws rather than broken configs. C's spread
// is just the differing image counts of a fixed-order dataset; it is effectively
// deterministic, and it sits ABOVE A's best draw.
//
// ONEDNN_VERBOSE=1 confirms the mechanism: arm A issues ~87k jit_uni_ncsp:*
// dispatches per short run, arm C issues zero.
// ---------------------------------------------------------------------------
enum class ConvForm { ForcedNchw, LibraryBlocked };

inline ConvForm conv_form() {
    static const ConvForm f = []() {
        const char* s = std::getenv("DROPBLOCK_CONV");
        if (s && (*s == 'A' || *s == 'a')) return ConvForm::ForcedNchw;
        return ConvForm::LibraryBlocked;
    }();
    return f;
}

// ---------------------------------------------------------------------------
// conv2d_bias implementation, shared by every generated actor file.
//
// It lives here, not in src/oneDNN/*_actors.cpp, because those files are written
// by model_codegen.py and are wiped on regeneration. Each actor keeps only a
// one-line forwarder, which is cheap to re-add.
// ---------------------------------------------------------------------------
inline void conv2d_bias_impl(
    int depthOutput, int depthInput, int sizeKernelHeight, int sizeKernelWidth,
    int strideHeight, int strideWidth, int dilationHeight, int dilationWidth,
    int inputHeight, int inputWidth, int padTop, int padLeft, int padBottom, int padRight,
    int outputHeight, int outputWidth, int grain_ch,
    float* input_0, float* input_1, float* input_2, float* output_0)
{
    using namespace dnnl;

    // Cache key = shape only. Spider2 DELAYED mode reallocates FIFOs each
    // iteration, so the weight pointer changes; we cache only the primitive and
    // redo the cheap reorder every firing. Do NOT make that reorder conditional
    // on the pointer having changed: a recycled FIFO can land on the address a
    // different weight slice used last iteration, and the cache would then serve
    // stale reordered weights.
    struct _Entry {
        convolution_forward prim;
        memory              weights_mem;
        memory::desc        weights_desc_optimal;
        memory::desc        src_plain_md, bias_md, dst_plain_md;  // the FIFO layout
        memory::desc        src_exec_md,  dst_exec_md;            // what the impl wants
        CachedReorder       src_ro;                               // plain -> blocked
        CachedReorderOut    dst_ro;                               // blocked -> plain
        bool                reorder_src = false;
        bool                reorder_dst = false;
        bool                ready       = false;
        const void*         last_weight_ptr = nullptr;
        // Reordered weights of IMMUTABLE sources only (rt::is_static_weights),
        // keyed by address: one entry per actor of this shape.
        std::map<const void*, memory> static_weights;
    };
    thread_local static std::map<std::vector<int>, _Entry> _cache;
    auto& _e = _cache[std::vector<int>{depthOutput, depthInput, sizeKernelHeight, sizeKernelWidth,
                                       strideHeight, strideWidth, dilationHeight, dilationWidth,
                                       inputHeight, inputWidth, padTop, padLeft, padBottom, padRight,
                                       outputHeight, outputWidth, grain_ch}];

    if (!_e.ready) {
        auto& eng = cpu_engine();
        memory::dims src_dims  = {1, depthInput, inputHeight, inputWidth};
        memory::dims w_dims    = {grain_ch, depthInput, sizeKernelHeight, sizeKernelWidth};
        memory::dims bias_dims = {grain_ch};
        memory::dims dst_dims  = {1, grain_ch, outputHeight, outputWidth};
        memory::dims strides   = {strideHeight, strideWidth};
        memory::dims dils      = {dilationHeight - 1, dilationWidth - 1};
        memory::dims pad_l     = {padTop, padLeft};
        memory::dims pad_r     = {padBottom, padRight};

        // The FIFOs are plain nchw whatever formulation we pick — that is the
        // contract with Spider2 and does not change.
        _e.src_plain_md = memory::desc(src_dims,  memory::data_type::f32, memory::format_tag::nchw);
        _e.dst_plain_md = memory::desc(dst_dims,  memory::data_type::f32, memory::format_tag::nchw);
        _e.bias_md      = memory::desc(bias_dims, memory::data_type::f32, memory::format_tag::a);
        auto w_any      = memory::desc(w_dims,    memory::data_type::f32, memory::format_tag::any);

        const bool blocked = (conv_form() == ConvForm::LibraryBlocked);
        auto src_req = blocked ? memory::desc(src_dims, memory::data_type::f32, memory::format_tag::any)
                               : _e.src_plain_md;
        auto dst_req = blocked ? memory::desc(dst_dims, memory::data_type::f32, memory::format_tag::any)
                               : _e.dst_plain_md;

        auto pd = convolution_forward::primitive_desc(eng,
            prop_kind::forward_inference,
            algorithm::convolution_direct,
            src_req, w_any, _e.bias_md, dst_req,
            strides, dils, pad_l, pad_r);

        // Ask the primitive what it actually chose. Under formulation A this is
        // nchw by construction and both flags stay false, so the execute path
        // below is identical to the original zero-copy one.
        _e.src_exec_md = pd.src_desc();
        _e.dst_exec_md = pd.dst_desc();
        _e.reorder_src = (_e.src_exec_md != _e.src_plain_md);
        _e.reorder_dst = (_e.dst_exec_md != _e.dst_plain_md);
        if (_e.reorder_src) _e.src_ro.init(_e.src_plain_md, _e.src_exec_md);
        if (_e.reorder_dst) _e.dst_ro.init(_e.dst_exec_md, _e.dst_plain_md);

        _e.weights_desc_optimal = pd.weights_desc();
        _e.prim                 = convolution_forward(pd);
        _e.ready                = true;
    }

    // Weights. FIFO-delivered weights are re-reordered every firing (see the
    // cache-key comment above). Weights read straight from the read-only mmap
    // (EXTERN_IN interfaces, tools/preesm/extern_weights.py) never change at a
    // given address, so their reorder is done once and reused.
    {
        memory::dims w_dims = {grain_ch, depthInput, sizeKernelHeight, sizeKernelWidth};
        const size_t w_bytes = sizeof(float) * (size_t)grain_ch * depthInput
                             * sizeKernelHeight * sizeKernelWidth;
        auto w_plain        = memory::desc(w_dims, memory::data_type::f32, memory::format_tag::oihw);
        if (is_static_weights(input_1, w_bytes)) {
            auto it = _e.static_weights.find(input_1);
            if (it == _e.static_weights.end())
                it = _e.static_weights.emplace(input_1,
                         reorder_to_optimal(input_1, w_plain, _e.weights_desc_optimal)).first;
            _e.weights_mem = it->second;
        } else {
            _e.weights_mem = reorder_to_optimal(input_1, w_plain, _e.weights_desc_optimal);
        }
        _e.last_weight_ptr  = input_1;
    }

    auto& stm = cpu_stream();
    memory src_mem = _e.reorder_src ? _e.src_ro.execute(input_0)
                                    : wrap(input_0, _e.src_plain_md);
    memory dst_mem = _e.reorder_dst ? _e.dst_ro.buffer()
                                    : wrap(output_0, _e.dst_plain_md);

    _e.prim.execute(stm, {
        {DNNL_ARG_SRC,     src_mem},
        {DNNL_ARG_WEIGHTS, _e.weights_mem},
        {DNNL_ARG_BIAS,    wrap(input_2, _e.bias_md)},
        {DNNL_ARG_DST,     dst_mem},
    });
    if (_e.reorder_dst) _e.dst_ro.execute(output_0);
    stm.wait();
}


} // namespace rt
