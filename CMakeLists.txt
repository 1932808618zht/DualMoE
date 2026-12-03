# =============================================================================
# DualMoE :: CMake build for the CUDA extension `_C`
#
# Build:
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
#         -DCMAKE_PREFIX_PATH="$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)')"
#   cmake --build build -j8
# =============================================================================
cmake_minimum_required(VERSION 3.18)
project(mini_dynamoe LANGUAGES CXX CUDA)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Resolve CUDA architecture: explicit cache/env override -> nvidia-smi -> 80.
set(MINI_DYNAMOE_CUDA_ARCH "" CACHE STRING "Target CUDA SM architecture (e.g. 80, 86)")
if(NOT MINI_DYNAMOE_CUDA_ARCH AND DEFINED ENV{MINI_DYNAMOE_CUDA_ARCH})
    set(MINI_DYNAMOE_CUDA_ARCH "$ENV{MINI_DYNAMOE_CUDA_ARCH}")
endif()
if(NOT MINI_DYNAMOE_CUDA_ARCH)
    execute_process(
        COMMAND nvidia-smi --query-gpu=compute_cap --format=csv,noheader
        OUTPUT_VARIABLE _SMI_CAP
        ERROR_QUIET
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(_SMI_CAP)
        string(REGEX REPLACE "\n.*" "" _SMI_CAP "${_SMI_CAP}")
        string(REPLACE "." "" MINI_DYNAMOE_CUDA_ARCH "${_SMI_CAP}")
    else()
        set(MINI_DYNAMOE_CUDA_ARCH "80")
    endif()
endif()
string(REPLACE "sm_" "" MINI_DYNAMOE_CUDA_ARCH "${MINI_DYNAMOE_CUDA_ARCH}")
string(REPLACE "." "" MINI_DYNAMOE_CUDA_ARCH "${MINI_DYNAMOE_CUDA_ARCH}")

set(CMAKE_CUDA_ARCHITECTURES "${MINI_DYNAMOE_CUDA_ARCH}")
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(CUDAToolkit REQUIRED)
find_package(Torch REQUIRED)

option(MINI_DYNAMOE_BUILD_PYTHON "Build the pybind11 extension _C" ON)

add_compile_options(
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
)

if(MINI_DYNAMOE_BUILD_PYTHON)
    find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)

    add_library(_C SHARED
        csrc/bindings.cpp
        csrc/kernels/smoke_kernel.cu
        csrc/kernels/fused_router_scan.cu
        csrc/kernels/fused_quant_permute.cu
        csrc/kernels/fused_unpermute_dequant.cu
        csrc/runtime/memory_pool.cu
        csrc/runtime/cublas_gemm.cu
        csrc/runtime/dynamo_runtime.cu
    )

    target_include_directories(_C PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/csrc
        ${TORCH_INCLUDE_DIRS}
        ${CUDAToolkit_INCLUDE_DIRS}
        ${Python3_INCLUDE_DIRS}
    )

    target_link_libraries(_C PRIVATE
        ${TORCH_LIBRARIES}
        CUDA::cublas
        Python3::Module
    )
    if(TARGET torch_python)
        target_link_libraries(_C PRIVATE torch_python)
    endif()

    target_compile_definitions(_C PRIVATE
        TORCH_EXTENSION_NAME=_C
        MINI_DYNAMOE_CUDA_ARCH="${MINI_DYNAMOE_CUDA_ARCH}"
    )

    set_target_properties(_C PROPERTIES
        PREFIX ""
        OUTPUT_NAME "_C"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
        BUILD_RPATH "${TORCH_INSTALL_PREFIX}/lib"
    )

    install(TARGETS _C LIBRARY DESTINATION python/mini_dynamoe)
endif()

message(STATUS "DualMoE: CUDA arch = sm_${MINI_DYNAMOE_CUDA_ARCH}")
message(STATUS "DualMoE: PyTorch at ${TORCH_INSTALL_PREFIX}")
