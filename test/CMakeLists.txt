function(rwkv_add_unit_test target_name source_file)
  add_executable(${target_name} ${source_file})
  target_link_libraries(${target_name} PRIVATE rwkv::backend)
  target_include_directories(${target_name} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/inference
    ${CMAKE_CURRENT_SOURCE_DIR}/kernels
    ${RWKV_MODELING_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/src/utils
    ${PROJECT_SOURCE_DIR}/quant/format
    ${PROJECT_SOURCE_DIR}/quant/kernels
  )
  target_compile_definitions(${target_name} PRIVATE RWKV_TEST_REPO_ROOT="${PROJECT_SOURCE_DIR}")
  if(MSVC)
    target_compile_options(${target_name} PRIVATE /O2 /utf-8 /EHsc)
  else()
    target_compile_options(${target_name} PRIVATE -O2)
  endif()
  add_test(NAME ${target_name} COMMAND ${target_name})
endfunction()

# Inference & runtime unit tests
rwkv_add_unit_test(rwkv_tokenizer_test ${CMAKE_CURRENT_SOURCE_DIR}/inference/tokenizer_test.cpp)
rwkv_add_unit_test(rwkv_json_schema_test ${CMAKE_CURRENT_SOURCE_DIR}/inference/json_schema_test.cpp)
rwkv_add_unit_test(rwkv_sampler_test ${CMAKE_CURRENT_SOURCE_DIR}/inference/sampler_test.cpp)

# Explicit opt-in only. Each full-vocabulary trace needs a model and about 6 GiB.
add_executable(rwkv_sampler_trace EXCLUDE_FROM_ALL inference/sampler_trace.cu)
target_include_directories(rwkv_sampler_trace PRIVATE
  ${PROJECT_SOURCE_DIR}/src/utils
  ${RWKV_MODELING_DIR}/include
)
target_link_libraries(rwkv_sampler_trace PRIVATE rwkv::backend)
rwkv_add_unit_test(rwkv_state_cache_test ${CMAKE_CURRENT_SOURCE_DIR}/inference/state_cache_test.cpp)
rwkv_add_unit_test(rwkv_uploaded_state_store_test ${CMAKE_CURRENT_SOURCE_DIR}/inference/uploaded_state_store_test.cpp)
rwkv_add_unit_test(rwkv_prefill_admission_test ${CMAKE_CURRENT_SOURCE_DIR}/inference/prefill_admission_test.cpp)
rwkv_add_unit_test(rwkv_inference_engine_test ${CMAKE_CURRENT_SOURCE_DIR}/inference/inference_engine_test.cpp)

rwkv_add_unit_test(rwkv_prompt_cache_test ${CMAKE_CURRENT_SOURCE_DIR}/inference/prompt_cache_test.cpp)
set_tests_properties(rwkv_prompt_cache_test PROPERTIES SKIP_RETURN_CODE 77)

rwkv_add_unit_test(rwkv_prefix_cache_index_test ${CMAKE_CURRENT_SOURCE_DIR}/inference/prefix_cache_index_test.cpp)
set_tests_properties(rwkv_prefix_cache_index_test PROPERTIES SKIP_RETURN_CODE 77)

rwkv_add_unit_test(rwkv_continuous_batching_test ${CMAKE_CURRENT_SOURCE_DIR}/inference/continuous_batching_test.cpp)
set_tests_properties(rwkv_continuous_batching_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)

rwkv_add_unit_test(rwkv_varlen_parity_test ${CMAKE_CURRENT_SOURCE_DIR}/inference/varlen_parity_test.cpp)
set_tests_properties(rwkv_varlen_parity_test PROPERTIES SKIP_RETURN_CODE 77)

rwkv_add_unit_test(rwkv_embed_forward_test ${CMAKE_CURRENT_SOURCE_DIR}/inference/embed_forward_test.cpp)
set_tests_properties(rwkv_embed_forward_test PROPERTIES SKIP_RETURN_CODE 77)

rwkv_add_unit_test(rwkv_mtp_test ${CMAKE_CURRENT_SOURCE_DIR}/inference/mtp_test.cpp)
set_tests_properties(rwkv_mtp_test PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME rwkv_mtp_test_k6 COMMAND rwkv_mtp_test --mtp-k 6)
set_tests_properties(rwkv_mtp_test_k6 PROPERTIES SKIP_RETURN_CODE 77)

rwkv_add_unit_test(rwkv_mtp_batch_test ${CMAKE_CURRENT_SOURCE_DIR}/inference/mtp_batch_test.cpp)
set_tests_properties(rwkv_mtp_batch_test PROPERTIES SKIP_RETURN_CODE 77)

# MiSS inference adapter unit tests
rwkv_add_unit_test(rwkv_miss_test ${CMAKE_CURRENT_SOURCE_DIR}/inference/miss_test.cpp)
set_tests_properties(rwkv_miss_test PROPERTIES SKIP_RETURN_CODE 77)

rwkv_add_unit_test(rwkv_miss_model_test ${CMAKE_CURRENT_SOURCE_DIR}/inference/miss_model_test.cpp)
set_tests_properties(rwkv_miss_model_test PROPERTIES SKIP_RETURN_CODE 77)

# Archive & CUDA kernel unit tests
rwkv_add_unit_test(rwkv_pth_archive_test ${CMAKE_CURRENT_SOURCE_DIR}/kernels/pth_archive_test.cpp)
rwkv_add_unit_test(rwkv_quantized_archive_test ${CMAKE_CURRENT_SOURCE_DIR}/kernels/quantized_archive_test.cpp)
rwkv_add_unit_test(rwkv_non4096_kernels_test ${CMAKE_CURRENT_SOURCE_DIR}/kernels/non4096_kernels_test.cpp)
rwkv_add_unit_test(rwkv_wkv_dplr_test ${CMAKE_CURRENT_SOURCE_DIR}/kernels/wkv_dplr_test.cpp)
set_tests_properties(rwkv_wkv_dplr_test PROPERTIES SKIP_RETURN_CODE 77)
rwkv_add_unit_test(rwkv_w8a16_kernels_test ${CMAKE_CURRENT_SOURCE_DIR}/kernels/w8a16_kernels_test.cpp)

rwkv_add_unit_test(rwkv_sb6_kernels_test ${CMAKE_CURRENT_SOURCE_DIR}/kernels/sb6_kernels_test.cpp)
set_tests_properties(rwkv_sb6_kernels_test PROPERTIES SKIP_RETURN_CODE 77)

rwkv_add_unit_test(rwkv_kernel_safety_test ${CMAKE_CURRENT_SOURCE_DIR}/kernels/kernel_safety_test.cpp)
set_tests_properties(rwkv_kernel_safety_test PROPERTIES SKIP_RETURN_CODE 77)

rwkv_add_unit_test(rwkv_quantized_model_test ${CMAKE_CURRENT_SOURCE_DIR}/kernels/quantized_model_test.cpp)
set_tests_properties(rwkv_quantized_model_test PROPERTIES SKIP_RETURN_CODE 77)

rwkv_add_unit_test(rwkv_mtp_attention_test ${CMAKE_CURRENT_SOURCE_DIR}/kernels/mtp_attention_test.cpp)
set_tests_properties(rwkv_mtp_attention_test PROPERTIES SKIP_RETURN_CODE 77)
