#pragma once
// ---------------------------------------------------------------------------
// Apache TVM runtime helpers for Spider2 actors.
//
// Counterpart of dnnl_utils.h for the TVM backend.  The execution model is
// different from oneDNN in one important way:
//
//   oneDNN : primitives are *built at runtime* from shape descriptors, and
//            weights must be reordered into a blocked layout before use.
//   TVM    : kernels are *compiled ahead of time* by tools/tvm/gen_tvm_kernels.py
//            into one shared library holding one exported function per
//            specialised shape.  At runtime an actor only looks the function up
//            by name (once, then cached) and calls it with DLTensor views of its
//            FIFOs.
//
// Consequences that matter for this project:
//   * No weight reorder, no weight cache, no reordered-buffer lifetime.  Weights
//     are consumed straight from the FIFO in plain OIHW.  This structurally
//     removes the stale-reordered-weight aliasing class of bug that bit the
//     oneDNN conv2d_bias under Spider2's DELAYED FIFO reuse (weight pointers
//     change every iteration; here nothing is derived from the pointer).
//   * Lookup results are cached per thread, so the steady-state firing path is
//     one map lookup + one function call, no locks.
//
// Threading: kernels are generated WITHOUT `parallel` loops, so TVM's internal
// thread pool is never spun up and cannot fight Spider2's pthreads (the same
// hazard that forces omp_set_num_threads(1) on the oneDNN path).  The env vars
// set in module() are belt-and-braces in case a tuned kernel does contain a
// parallel loop.
//
// Built and tested against TVM 0.25 (tvm-ffi: tvm::ffi::Module / ffi::Function).
// The shim below also accepts the pre-0.20 layout (tvm::runtime::Module /
// PackedFunc), where Module lived in <tvm/runtime/module.h>.
// ---------------------------------------------------------------------------

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <mutex>
#include <set>
#include <string>
#include <utility>

#if defined(__has_include)
#  if __has_include(<tvm/ffi/extra/module.h>)
#    define RT_TVM_HAS_FFI 1
#  endif
#endif

#ifdef RT_TVM_HAS_FFI
#  include <dlfcn.h>
#  include <dlpack/dlpack.h>
#  include <tvm/ffi/function.h>
#  include <tvm/ffi/extra/module.h>
#  include <tvm/ffi/extra/c_env_api.h>
// TypeTraits<DLTensor*> lives in container/tensor.h on some TVM revisions
// (moved out of type_traits.h) -- without it, rt::tvmrt::call()'s DLTensor*
// arguments fail to convert to AnyView (convert_enabled resolves false)
// with an opaque enable_if/SFINAE error at the call site instead of a
// missing-declaration one, since the specialization is merely invisible,
// not absent.
#  include <tvm/ffi/container/tensor.h>
#else
#  include <dlpack/dlpack.h>
#  include <tvm/runtime/module.h>
#  include <tvm/runtime/packed_func.h>
#endif

namespace rt {
namespace tvmrt {

#ifdef RT_TVM_HAS_FFI
using Module = ::tvm::ffi::Module;
using Func   = ::tvm::ffi::Function;
inline Func null_func() { return Func(nullptr); }
inline Func module_lookup(Module& m, const std::string& name) {
    auto opt = m->GetFunction(name, /*query_imports=*/true);
    return opt.has_value() ? *opt : null_func();
}
inline Module load_module(const char* path) { return Module::LoadFromFile(path); }
#else
using Module = ::tvm::runtime::Module;
using Func   = ::tvm::runtime::PackedFunc;
inline Func null_func() { return Func(); }
inline Func module_lookup(Module& m, const std::string& name) {
    return m.GetFunction(name, /*query_imports=*/true);
}
inline Module load_module(const char* path) { return Module::LoadFromFile(path); }
#endif

// ---------------------------------------------------------------------------
// Kernel library.
//
// Path resolution: $TVM_KERNEL_LIB if set, else "r32_c10_tvm_kernels.so" in the
// working directory (same convention as weights.bin / dat files).
// A missing library is fatal: the whole point of this build is to run on TVM,
// so silently degrading to reference C code would make a "it works" result
// meaningless.
// ---------------------------------------------------------------------------
inline const char* library_path() {
    const char* p = std::getenv("TVM_KERNEL_LIB");
    // Keep the "./" — dlopen() only searches the working directory for names
    // that contain a slash; a bare filename goes to the linker search path.
    return (p && *p) ? p : "./r32_c10_tvm_kernels.so";
}

inline bool strict_mode() {
    const char* s = std::getenv("TVM_ACTORS_STRICT");
    return s && *s && std::strcmp(s, "0") != 0;
}

// ---------------------------------------------------------------------------
// Backend context symbols.
//
// A generated kernel that needs a scratch buffer calls through the weak
// __TVMBackendAllocWorkspace / __TVMBackendFreeWorkspace slots in its own .so,
// which the module loader patches from tvm-ffi's context-symbol registry.  That
// registry is populated by libtvm_runtime — but only when something has caused
// its registration to run, which loading it as a link-time dependency does not.
// An unpatched slot is a NULL call at kernel entry, i.e. a segfault.
//
// The generated kernels are built to need no workspace at all (see
// gen_tvm_kernels.py: the conv bias is folded into the reduction, pooling
// scales inside the reduction), so this is a safety net for kernels that do —
// e.g. average pooling with padding and count_include_pad=0.  If the symbols
// are not reachable, we leave the registry alone and such a kernel is simply
// not usable; the common ones still are.
// ---------------------------------------------------------------------------
inline void register_backend_symbols() {
#ifdef RT_TVM_HAS_FFI
    static const char* kNames[] = {"TVMBackendAllocWorkspace", "TVMBackendFreeWorkspace"};
    for (const char* name : kNames) {
        if (void* sym = ::dlsym(RTLD_DEFAULT, name)) {
            TVMFFIEnvModRegisterContextSymbol(name, sym);
        }
    }
#endif
}

inline Module& module() {
    static Module mod = [] {
        // TVM reads these once, when its thread pool is first touched.  Set them
        // before any TVM call.  setenv(..., 0) does not override a user value.
        ::setenv("TVM_NUM_THREADS", "1", 0);   // never oversubscribe Spider2 cores
        ::setenv("TVM_BIND_THREADS", "0", 0);  // Spider2 owns thread affinity
        register_backend_symbols();            // must precede LoadFromFile
        const char* path = library_path();
        try {
            return load_module(path);
        } catch (const std::exception& e) {
            std::fprintf(stderr,
                "[tvm] FATAL: cannot load kernel library '%s': %s\n"
                "[tvm] Build it first:\n"
                "[tvm]   python3 tools/tvm/gen_tvm_kernels.py -o %s\n"
                "[tvm] or point TVM_KERNEL_LIB at an existing one.\n",
                path, e.what(), path);
            std::abort();
        }
    }();
    return mod;
}

// ---------------------------------------------------------------------------
// Symbol lookup.  GetFunction is not documented as thread-safe (it walks and
// caches into the import tree), so serialise it; the per-thread caches in front
// of this make it a once-per-(thread, shape) cost.
// Returns an undefined Func when the kernel is not in the library.
// ---------------------------------------------------------------------------
inline Func lookup(const std::string& name) {
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    try {
        return module_lookup(module(), name);
    } catch (const std::exception&) {
        return null_func();
    }
}

// One-time-per-name diagnostic for a shape the codegen script did not emit.
inline void report_missing(const std::string& name) {
    static std::mutex mu;
    static std::set<std::string> seen;
    {
        std::lock_guard<std::mutex> lk(mu);
        if (!seen.insert(name).second) return;
    }
    std::fprintf(stderr,
        "[tvm] kernel '%s' not found in %s\n"
        "[tvm]   -> add the shape to tools/tvm/gen_tvm_kernels.py and rebuild,\n"
        "[tvm]      or run with TVM_ACTORS_STRICT=1 to make this fatal.\n"
        "[tvm]   falling back to the reference C implementation for this shape.\n",
        name.c_str(), library_path());
    if (strict_mode()) std::abort();
}

// Resolve once per thread; undefined results are cached too so a missing kernel
// costs one lookup per thread, not one per firing.
inline Func resolve(const std::string& name) {
    Func f = lookup(name);
    if (!f.defined()) report_missing(name);
    return f;
}

// ---------------------------------------------------------------------------
// Buffer alignment.
//
// By default TVM declares every entry buffer with data_alignment 64
// (kAllocAlignment — what its own allocator guarantees) and the LLVM backend
// then emits *aligned* vector moves (vmovaps).  Hand such a kernel a pointer
// that is not 64-byte aligned and it segfaults, at an address that looks like
// an out-of-bounds access rather than an alignment fault.
//
// Spider2 FIFO pointers are not 64-byte aligned (its allocators default to
// alignof(uint64_t)), so gen_tvm_kernels.py builds kernels with
// --buffer-align 4 by default: unaligned moves, no alignment requirement, no
// measurable cost on x86.
//
// This guard must therefore agree with how the library was generated.  It
// defaults to 4 to match; set TVM_KERNEL_ALIGN=64 if you generated with
// --buffer-align 64 (only sensible if you also guarantee aligned FIFOs, e.g.
// via spider::api::setStackAllocatorPolicy(...)).  A mismatch shows up as a
// one-time message and a fall back to the reference C path, not a crash.
// ---------------------------------------------------------------------------
inline std::uintptr_t required_alignment() {
    static const std::uintptr_t a = [] {
        const char* s = std::getenv("TVM_KERNEL_ALIGN");
        const long v = (s && *s) ? std::strtol(s, nullptr, 10) : 4;
        // must be a power of two and at least alignof(float)
        return (v >= 4 && (v & (v - 1)) == 0) ? static_cast<std::uintptr_t>(v)
                                              : static_cast<std::uintptr_t>(4);
    }();
    return a;
}

inline bool aligned(const void* p) {
    return (reinterpret_cast<std::uintptr_t>(p) & (required_alignment() - 1)) == 0;
}

template <typename... Ptrs>
inline bool all_aligned(Ptrs... ps) {
    return (aligned(static_cast<const void*>(ps)) && ...);
}

inline void report_misaligned(const std::string& kernel) {
    static std::mutex mu;
    static std::set<std::string> seen;
    {
        std::lock_guard<std::mutex> lk(mu);
        if (!seen.insert(kernel).second) return;
    }
    std::fprintf(stderr,
        "[tvm] '%s' got a buffer that is not %d-byte aligned, which is what this\n"
        "[tvm]   build expects the kernels to have been generated for.  Falling back\n"
        "[tvm]   to the reference C implementation for this firing.\n"
        "[tvm]   Fix: regenerate with --buffer-align %d (the default is 4), or set\n"
        "[tvm]   TVM_KERNEL_ALIGN to whatever --buffer-align the library was built with.\n"
        "[tvm]   (TVM_ACTORS_STRICT=1 makes this fatal instead.)\n",
        kernel.c_str(), (int)required_alignment(), (int)required_alignment());
    if (strict_mode()) std::abort();
}

// ---------------------------------------------------------------------------
// Zero-copy DLTensor view over a Spider2 FIFO pointer.
//
// Deliberately no implicit conversion to DLTensor*: the call operator is a
// template, so a user-defined conversion would never be applied.  Call .dl().
// The view must outlive the call (locals in the actor body do).
// ---------------------------------------------------------------------------
struct Tensor {
    DLTensor t{};
    int64_t  dims[6]{};

    Tensor(const void* data, std::initializer_list<int64_t> shape) {
        int i = 0;
        for (int64_t d : shape) dims[i++] = d;
        t.data        = const_cast<void*>(data);
        t.device      = DLDevice{kDLCPU, 0};
        t.ndim        = i;
        t.dtype       = DLDataType{kDLFloat, 32, 1};
        t.shape       = dims;
        t.strides     = nullptr;   // compact row-major
        t.byte_offset = 0;
    }

    DLTensor* dl() { return &t; }
};

// ---------------------------------------------------------------------------
// Call wrapper: turns a TVM exception (shape/dtype assertion failure inside the
// generated kernel, most likely a codegen/runtime shape disagreement) into a
// message that names the kernel instead of an opaque terminate().
// ---------------------------------------------------------------------------
template <typename... Args>
inline void call(const Func& f, const std::string& name, Args&&... args) {
    try {
        f(std::forward<Args>(args)...);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[tvm] kernel '%s' failed: %s\n", name.c_str(), e.what());
        std::abort();
    }
}

} // namespace tvmrt
} // namespace rt
