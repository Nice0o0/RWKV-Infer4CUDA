set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")

function(rwkv_add_tool target_name source_file)
  add_executable(${target_name} ${source_file})
  target_include_directories(${target_name} PRIVATE
    ${RWKV_MODELING_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/quant/format
    ${PROJECT_SOURCE_DIR}/quant/kernels
  )
  target_link_libraries(${target_name} PRIVATE rwkv::backend rwkv::version)
  rwkv_optimize_target(${target_name})
endfunction()

# Offline W8A16 / AsymA16 (SB6) model quantizer
find_package(OpenMP QUIET COMPONENTS CXX)
add_executable(rwkv_quantize
  quantize.cpp
  ${PROJECT_SOURCE_DIR}/src/io/peft_merge.cpp
  ${PROJECT_SOURCE_DIR}/src/io/pth_archive.cpp
  ${PROJECT_SOURCE_DIR}/src/io/pth_tensor.cpp
  ${PROJECT_SOURCE_DIR}/src/io/fingerprint.cpp
  ${PROJECT_SOURCE_DIR}/quant/format/quantized_archive.cpp
)
target_include_directories(rwkv_quantize PRIVATE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/quant/format
)
target_link_libraries(rwkv_quantize PRIVATE ${RWKV_JSON_TARGET} OpenSSL::Crypto rwkv::version)
if(OpenMP_CXX_FOUND)
  target_link_libraries(rwkv_quantize PRIVATE OpenMP::OpenMP_CXX)
endif()
rwkv_optimize_target(rwkv_quantize)
rwkv_configure_runtime_bundle(rwkv_quantize)

# Streaming CLI inference tool
rwkv_add_tool(rwkv_cli cli_main.cpp)
rwkv_configure_runtime_bundle(rwkv_cli
  ASSETS ${PROJECT_SOURCE_DIR}/assets/rwkv_vocab_v20230424.txt
)

# Model & kernel benchmark / validation tools
rwkv_add_tool(rwkv_model_bench bench_model.cpp)
rwkv_add_tool(rwkv_w8a16_bench bench_w8a16.cpp)
rwkv_add_tool(rwkv_prefill_bench bench_prefill.cpp)
rwkv_add_tool(rwkv_quantized_kernel_bench bench_quantized.cpp)
rwkv_add_tool(rwkv_miss_bench bench_miss.cpp)
rwkv_add_tool(rwkv_profile_model profile_model.cpp)
rwkv_add_tool(rwkv_quantized_smoke quantized_smoke.cpp)
rwkv_add_tool(rwkv_quantized_validate validate_quantized.cpp)
rwkv_add_tool(rwkv_dequantize_reference dequantize_reference.cpp)
