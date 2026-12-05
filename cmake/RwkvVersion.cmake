include_guard(GLOBAL)

set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/VERSION")
file(STRINGS "${PROJECT_SOURCE_DIR}/VERSION" RWKV_INFER4CUDA_VERSION LIMIT_COUNT 1)
string(STRIP "${RWKV_INFER4CUDA_VERSION}" RWKV_INFER4CUDA_VERSION)
if(NOT RWKV_INFER4CUDA_VERSION)
  message(FATAL_ERROR "VERSION file is empty")
endif()

configure_file(
  "${PROJECT_SOURCE_DIR}/cmake/templates/version.hpp.in"
  "${PROJECT_BINARY_DIR}/generated/rwkv/version.hpp"
  @ONLY
)
add_library(rwkv_version INTERFACE)
add_library(rwkv::version ALIAS rwkv_version)
target_include_directories(rwkv_version INTERFACE "${PROJECT_BINARY_DIR}/generated")
