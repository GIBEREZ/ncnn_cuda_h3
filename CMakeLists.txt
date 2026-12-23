cmake_minimum_required(VERSION 3.24)
project(ncnn_cuda_h3 LANGUAGES C CXX CUDA)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
include(GNUInstallDirs)
include(cmake/h3_upstream.cmake)
# On Chinese MSVC a UTF-8 console can make CMake decode /showIncludes as
# CP936 twice. Ninja then silently misses header dependencies on rebuilds.
if(MSVC AND CMAKE_GENERATOR MATCHES "Ninja")
    string(HEX "${CMAKE_CL_SHOWINCLUDES_PREFIX}" h3_prefix)
    if(h3_prefix MATCHES "^e5a889e384a6e589b03a20e98d96e591ad")
        set(CMAKE_CL_SHOWINCLUDES_PREFIX "注意: 包含文件:  ")
    endif()
endif()
find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)
set(H3_CUDA_ARCHITECTURES "native" CACHE STRING "CUDA SMs to build for (e.g. 89 or native)")
set(NCNN_CUDA ON CACHE BOOL "" FORCE)
set(NCNN_VULKAN OFF CACHE BOOL "" FORCE)
# In static CPU builds the compiler may accept intrinsics that the host does
# not implement. Limit the auxiliary x86 code to AVX2 (including BF16 casts).
if(NOT NCNN_RUNTIME_CPU)
    foreach(feature AVX512 AVXVNNI AVXVNNIINT8 AVXVNNIINT16 AVXNECONVERT XOP FMA4)
        set(NCNN_${feature} OFF CACHE BOOL "" FORCE)
    endforeach()
endif()
foreach(feature INT8 WEIGHT_QUANT BF16 BATCH STRING STDIO)
    set(NCNN_${feature} ON CACHE BOOL "" FORCE)
endforeach()
foreach(feature BUILD_TOOLS BUILD_EXAMPLES BUILD_TESTS BUILD_BENCHMARK PYTHON INSTALL_SDK)
    set(NCNN_${feature} OFF CACHE BOOL "" FORCE)
endforeach()
if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/ncnn-cuda/CMakeLists.txt")
    message(FATAL_ERROR "Place GIBEREZ/ncnn-cuda in ncnn-cuda/ first. See README.md.")
endif()
add_subdirectory(ncnn-cuda EXCLUDE_FROM_ALL)
# Resolve device symbols only when linking executables. Otherwise a static
# archive can retain a device image from before a kernel-only rebuild.
set_target_properties(ncnn_cuda_lib ncnn PROPERTIES
    CUDA_ARCHITECTURES "${H3_CUDA_ARCHITECTURES}"
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF)
include(cmake/deps_codec.cmake)
add_subdirectory(src)

# A source checkout can include a local CTest suite.
include("${CMAKE_CURRENT_SOURCE_DIR}/tests/CTest.cmake" OPTIONAL)
