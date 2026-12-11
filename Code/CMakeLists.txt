cmake_minimum_required(VERSION 3.10)
project(dropBlock CXX C)

# ============================================================================
#  dropBlock: BlockDrop ResNets as PiSDF graphs, executed by the Spider2 runtime
#
#  Choose what to build with three options (edit the defaults below, or pass
#  them with -D on the command line):
#
#    NETWORK         R32_C10 | R32_C100 | R110_C10 | R110_C100 | R101_ImgNet
#    MODE            dynamic (block dropping, backbone + policy network)
#                    static  (the original network, no policy)
#    KERNEL_BACKEND  oneDNN | TVM
#
#  The PREESM-generated Spider2 code of the same NETWORK/MODE must be in
#  GENERATED_DIR (default: Code/generated), see the top-level README.
# ============================================================================

set(NETWORK "R32_C10" CACHE STRING "R32_C10, R32_C100, R110_C10, R110_C100 or R101_ImgNet")
set_property(CACHE NETWORK PROPERTY STRINGS R32_C10 R32_C100 R110_C10 R110_C100 R101_ImgNet)

set(MODE "dynamic" CACHE STRING "dynamic or static")
set_property(CACHE MODE PROPERTY STRINGS dynamic static)

set(KERNEL_BACKEND "oneDNN" CACHE STRING "oneDNN or TVM")
set_property(CACHE KERNEL_BACKEND PROPERTY STRINGS oneDNN TVM)

set(DROPBLOCK_ROOT ${CMAKE_CURRENT_SOURCE_DIR})
set(GENERATED_DIR "${DROPBLOCK_ROOT}/generated" CACHE PATH
    "Directory holding the PREESM-generated (and edited) spider2-*.cpp/h of the selected NETWORK and MODE")

# Spider2: source tree (internal headers) and the directory holding libspider2.so.
set(SPIDER2_SOURCE_DIR "$ENV{SPIDER2_SOURCE_DIR}" CACHE PATH
    "Root of the Spider2 source tree, i.e. the directory containing libspider/")
set(SPIDER2_LIBRARY_DIR "$ENV{SPIDER2_LIBRARY_DIR}" CACHE PATH
    "Directory containing libspider2.so (default: <SPIDER2_SOURCE_DIR>/build/lib)")

# ----------------------------------------------------------------------------
#  Model selection
# ----------------------------------------------------------------------------
# Granularity tag of the fine-tuned (block-drop) checkpoint of each network.
set(_gamma_R32_C10     G5)
set(_gamma_R32_C100    G5)
set(_gamma_R110_C10    G10)
set(_gamma_R110_C100   G5)
set(_gamma_R101_ImgNet G5)

if (NOT DEFINED _gamma_${NETWORK})
    message(FATAL_ERROR "Unknown NETWORK \"${NETWORK}\"")
endif ()

if (MODE STREQUAL "static")
    set(MODEL_NAME "${NETWORK}_FUSED_STATIC")
    set(DYNAMIC_MODEL FALSE)
elseif (MODE STREQUAL "dynamic")
    set(MODEL_NAME "${NETWORK}_${_gamma_${NETWORK}}_FUSED_B")
    set(POLICY_MODEL_NAME "${NETWORK}_${_gamma_${NETWORK}}_FUSED_P")
    set(DYNAMIC_MODEL TRUE)
else ()
    message(FATAL_ERROR "MODE must be dynamic or static (got \"${MODE}\")")
endif ()

if (NETWORK STREQUAL "R101_ImgNet")
    set(DATASET "ImageNet")
else ()
    set(DATASET "CIFAR")
endif ()

# CIFAR pre-processing of each checkpoint: only ResNet-32/CIFAR-10 was trained on
# mean/std-normalised input, the other CIFAR checkpoints on x/255.
if (NETWORK MATCHES "_C100$")
    set(CIFAR_VARIANT 100)
else ()
    set(CIFAR_VARIANT 10)
endif ()
if (NETWORK STREQUAL "R32_C10")
    set(CIFAR_RAW_INPUT 0)
else ()
    set(CIFAR_RAW_INPUT 1)
endif ()

message(STATUS "NETWORK=${NETWORK}  MODE=${MODE}  KERNEL_BACKEND=${KERNEL_BACKEND}")
message(STATUS "Model actors: ${MODEL_NAME}" "${POLICY_MODEL_NAME}")

# ----------------------------------------------------------------------------
#  Build type, threads, OpenMP
# ----------------------------------------------------------------------------
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif ()
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/${CMAKE_BUILD_TYPE})
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Threads REQUIRED)
find_package(OpenMP)
if (OpenMP_CXX_FOUND)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
endif ()

# ----------------------------------------------------------------------------
#  Spider2
# ----------------------------------------------------------------------------
if (NOT EXISTS "${SPIDER2_SOURCE_DIR}/libspider/api/spider.h")
    message(FATAL_ERROR "SPIDER2_SOURCE_DIR (\"${SPIDER2_SOURCE_DIR}\") is not a Spider2 source tree. "
            "Pass -DSPIDER2_SOURCE_DIR=<path to the spider2 clone>.")
endif ()
if (NOT SPIDER2_LIBRARY_DIR)
    set(SPIDER2_LIBRARY_DIR "${SPIDER2_SOURCE_DIR}/build/lib")
endif ()
find_library(SPIDER2_LIBRARY NAMES spider2 HINTS ${SPIDER2_LIBRARY_DIR} NO_DEFAULT_PATH)
if (NOT SPIDER2_LIBRARY)
    message(FATAL_ERROR "libspider2.so not found in ${SPIDER2_LIBRARY_DIR}. "
            "Build Spider2 first or pass -DSPIDER2_LIBRARY_DIR=<dir>.")
endif ()
message(STATUS "Spider2: ${SPIDER2_LIBRARY}")

# ----------------------------------------------------------------------------
#  Sources
# ----------------------------------------------------------------------------
file(GLOB source_files ${DROPBLOCK_ROOT}/src/common/*.cpp)
if (DATASET STREQUAL "ImageNet")
    list(FILTER source_files EXCLUDE REGEX "/(image_loader|output)\\.cpp$")
else ()
    list(FILTER source_files EXCLUDE REGEX "/(imagenet_loader|imagenet_output)\\.cpp$")
endif ()

set(_backend_dir ${KERNEL_BACKEND})
if (NOT KERNEL_BACKEND STREQUAL "oneDNN" AND NOT KERNEL_BACKEND STREQUAL "TVM")
    message(FATAL_ERROR "KERNEL_BACKEND must be oneDNN or TVM (got \"${KERNEL_BACKEND}\")")
endif ()
list(APPEND source_files ${DROPBLOCK_ROOT}/src/${_backend_dir}/${MODEL_NAME}_actors.cpp)
if (DYNAMIC_MODEL)
    list(APPEND source_files ${DROPBLOCK_ROOT}/src/${_backend_dir}/${POLICY_MODEL_NAME}_actors.cpp)
endif ()
set(EXTRA_INCLUDE_DIRS ${DROPBLOCK_ROOT}/include/${_backend_dir})

# ----------------------------------------------------------------------------
#  oneDNN (+ CBLAS for the Gemm actors)
# ----------------------------------------------------------------------------
if (KERNEL_BACKEND STREQUAL "oneDNN")
    find_path(DNNL_INCLUDE_DIR dnnl.hpp HINTS $ENV{DNNLROOT}/include PATH_SUFFIXES oneapi/dnnl)
    find_library(DNNL_LIBRARY NAMES dnnl HINTS $ENV{DNNLROOT}/lib)
    find_path(CBLAS_INCLUDE_DIR cblas.h PATH_SUFFIXES openblas x86_64-linux-gnu)
    find_library(BLAS_LIBRARY NAMES openblas cblas blas)
    if (NOT DNNL_LIBRARY OR NOT DNNL_INCLUDE_DIR)
        message(FATAL_ERROR "oneDNN not found (apt install libdnnl-dev, or set DNNLROOT).")
    endif ()
    if (NOT BLAS_LIBRARY OR NOT CBLAS_INCLUDE_DIR)
        message(FATAL_ERROR "CBLAS not found (apt install libopenblas-dev).")
    endif ()
    message(STATUS "oneDNN: ${DNNL_LIBRARY}")
    message(STATUS "BLAS  : ${BLAS_LIBRARY}")
    list(APPEND EXTRA_INCLUDE_DIRS ${DNNL_INCLUDE_DIR} ${CBLAS_INCLUDE_DIR})
    set(BACKEND_LINK_LIBRARIES ${DNNL_LIBRARY} ${BLAS_LIBRARY})
endif ()

# ----------------------------------------------------------------------------
#  TVM (kernels are precompiled into a shared library, see tools/tvm/)
# ----------------------------------------------------------------------------
if (KERNEL_BACKEND STREQUAL "TVM")
    # Either a Python environment with the apache-tvm wheel ...
    set(TVM_PYTHON "$ENV{HOME}/tvm-env/bin/python" CACHE PATH
        "Python interpreter with TVM >= 0.20 (tvm, tvm_ffi) installed; empty to use TVM_HOME")
    # ... or a built TVM source tree.
    set(TVM_HOME "$ENV{TVM_HOME}" CACHE PATH "Built TVM source tree (used when TVM_PYTHON is empty)")

    if (TVM_PYTHON)
        execute_process(
            COMMAND ${TVM_PYTHON} -c
                "import os,tvm,tvm_ffi;print(os.path.dirname(tvm.__file__));print(os.path.dirname(tvm_ffi.__file__))"
            OUTPUT_VARIABLE _tvm_pkg_dirs OUTPUT_STRIP_TRAILING_WHITESPACE
            RESULT_VARIABLE _tvm_probe_rc ERROR_QUIET)
        if (NOT _tvm_probe_rc EQUAL 0)
            message(FATAL_ERROR "TVM_PYTHON=${TVM_PYTHON} cannot import tvm / tvm_ffi.")
        endif ()
        string(REPLACE "\n" ";" _tvm_pkg_dirs "${_tvm_pkg_dirs}")
        list(GET _tvm_pkg_dirs 0 TVM_PKG_DIR)
        list(GET _tvm_pkg_dirs 1 TVM_FFI_PKG_DIR)
        message(STATUS "TVM package: ${TVM_PKG_DIR}")
    endif ()

    find_path(TVM_FFI_INCLUDE_DIR tvm/ffi/extra/module.h
        HINTS ${TVM_FFI_PKG_DIR}/include ${TVM_HOME}/ffi/include ${TVM_HOME}/3rdparty/tvm-ffi/include)
    find_path(TVM_INCLUDE_DIR tvm/runtime/base.h
        HINTS ${TVM_PKG_DIR}/include ${TVM_HOME}/include)
    find_path(DLPACK_INCLUDE_DIR dlpack/dlpack.h
        HINTS ${TVM_FFI_PKG_DIR}/include
              ${TVM_HOME}/3rdparty/tvm-ffi/3rdparty/dlpack/include
              ${TVM_HOME}/3rdparty/dlpack/include)
    find_library(TVM_FFI_LIBRARY NAMES tvm_ffi
        HINTS ${TVM_FFI_PKG_DIR}/lib ${TVM_HOME}/build/lib ${TVM_HOME}/build)
    find_library(TVM_RUNTIME_LIBRARY NAMES tvm_runtime
        HINTS ${TVM_PKG_DIR}/lib ${TVM_HOME}/build/lib ${TVM_HOME}/build)
    if (NOT TVM_FFI_LIBRARY AND NOT TVM_RUNTIME_LIBRARY)
        message(FATAL_ERROR "TVM not found. Pass -DTVM_PYTHON=<venv>/bin/python or -DTVM_HOME=<tvm build tree>.")
    endif ()

    foreach (_dir ${TVM_FFI_INCLUDE_DIR} ${TVM_INCLUDE_DIR} ${DLPACK_INCLUDE_DIR})
        list(APPEND EXTRA_INCLUDE_DIRS ${_dir})
    endforeach ()

    # libtvm_ffi loads the kernel library and carries the calling convention.
    # libtvm_runtime is kept (--no-as-needed) so that kernels needing a workspace
    # find TVMBackendAllocWorkspace.
    set(BACKEND_LINK_LIBRARIES "")
    if (TVM_FFI_LIBRARY)
        list(APPEND BACKEND_LINK_LIBRARIES ${TVM_FFI_LIBRARY})
    endif ()
    if (TVM_RUNTIME_LIBRARY)
        list(APPEND BACKEND_LINK_LIBRARIES -Wl,--no-as-needed ${TVM_RUNTIME_LIBRARY} -Wl,--as-needed)
    endif ()
    list(APPEND BACKEND_LINK_LIBRARIES ${CMAKE_DL_LIBS})
endif ()

# ----------------------------------------------------------------------------
#  Executable
# ----------------------------------------------------------------------------
file(GLOB_RECURSE generated_files ${GENERATED_DIR}/*.cpp ${GENERATED_DIR}/*.h)
if (NOT generated_files)
    message(FATAL_ERROR "No PREESM-generated code in ${GENERATED_DIR}: generate it first (see README, step 3).")
endif ()

add_executable(dropBlock ${source_files} ${generated_files})

target_include_directories(dropBlock PRIVATE
    ${DROPBLOCK_ROOT}/include/common
    ${GENERATED_DIR}
    ${EXTRA_INCLUDE_DIRS}
    ${SPIDER2_SOURCE_DIR}/libspider
    ${SPIDER2_SOURCE_DIR}/libspider/api
)

# Data files: the binary opens them at these absolute paths (overridable at run time
# for the CIFAR file with CIFAR_FILE).
set(_dat "${DROPBLOCK_ROOT}/dat")
if (DYNAMIC_MODEL)
    set(_static_weights "${_dat}/fused/${MODEL_NAME}_weights.bin")
    set(_policy_weights "${_dat}/fused/${POLICY_MODEL_NAME}_weights.bin")
    target_compile_definitions(dropBlock PRIVATE
        WEIGHTS_FILE_P="${_policy_weights}" POLICY_WEIGHTS_FILE="${_policy_weights}")
else ()
    set(_static_weights "${_dat}/fused/${MODEL_NAME}_weights.bin")
endif ()
if (NOT EXISTS "${_static_weights}")
    message(WARNING "${_static_weights} not found: run Code/tools/get_weights.sh before running the binary.")
endif ()
target_compile_definitions(dropBlock PRIVATE
    STATIC_WEIGHTS_FILE="${_static_weights}"
    CIFAR10_BINARY_FILE="${_dat}/test_batch.bin"
    CIFAR100_BINARY_FILE="${_dat}/test.bin"
    IMAGENET_BINARY_FILE="${_dat}/imagenet_val.bin"
    IMAGENET_CLASSES_FILE="${_dat}/imagenet_classes.txt"
    CIFAR_VARIANT=${CIFAR_VARIANT}
    CIFAR_RAW_INPUT=${CIFAR_RAW_INPUT})

target_link_libraries(dropBlock PRIVATE
    Threads::Threads
    ${SPIDER2_LIBRARY}
    ${BACKEND_LINK_LIBRARIES}
    m)
set_target_properties(dropBlock PROPERTIES
    BUILD_RPATH "${SPIDER2_LIBRARY_DIR}"
    INSTALL_RPATH "${SPIDER2_LIBRARY_DIR}")

# The backbone and the policy-network actor files each define the operators they
# share (conv2d_bias_relu, ...) with identical bodies: let the linker keep the first.
target_link_options(dropBlock PRIVATE LINKER:--allow-multiple-definition)
