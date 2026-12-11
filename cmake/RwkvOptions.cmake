include_guard(GLOBAL)

option(RWKV_BUILD_SERVER "Build OpenAI-compatible HTTP inference server (requires Drogon)" ON)
option(RWKV_BUILD_TOOLS "Build CLI, offline quantizer, and benchmark tools" ON)
option(RWKV_BUILD_TESTS "Build inference and CUDA kernel unit tests" ON)
option(RWKV_GC_SECTIONS "Enable section garbage collection to reduce binary size" ON)
option(RWKV_AUTO_STRIP "Strip release executables after linking when possible" ON)
option(RWKV_MSVC_LTCG "Enable MSVC link-time code generation" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES "native" CACHE STRING "CUDA SM architectures (e.g. native, 75;80;86;89;90;100;120)")
endif()
