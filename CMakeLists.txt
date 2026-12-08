cmake_minimum_required(VERSION 3.24)

project(RWKV-Infer4CUDA LANGUAGES CXX CUDA)

list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")

include(RwkvOptions)
include(RwkvDependencies)
include(RwkvCompilerOptions)
include(RwkvPackaging)
include(RwkvVersion)

set(RWKV_MODELING_DIR "${PROJECT_SOURCE_DIR}/cuda/modeling_rwkv7")

add_subdirectory(src)

if(RWKV_BUILD_TOOLS)
  add_subdirectory(tools)
endif()

if(RWKV_BUILD_TESTS)
  enable_testing()
  add_subdirectory(test)
endif()

get_property(RWKV_BUNDLE_TARGETS GLOBAL PROPERTY RWKV_BUNDLE_TARGETS)
if(RWKV_BUNDLE_TARGETS)
  add_custom_target(bundle_all DEPENDS ${RWKV_BUNDLE_TARGETS})
endif()
