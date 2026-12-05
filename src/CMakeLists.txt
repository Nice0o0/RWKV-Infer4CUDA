set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")

set(RWKV_CORE_HOST_SOURCES
  io/pth_archive.cpp
  io/pth_tensor.cpp
  io/pth_writer.cpp
  io/fingerprint.cpp
  miss/adapter.cpp
  ${PROJECT_SOURCE_DIR}/quant/format/quantized_archive.cpp
  inference/tokenizer.cpp
  utils/tokenizer.cpp
  inference/sampler.cpp
  inference/inference_engine.cpp
  server/prefill_admission.cpp
  server/state_cache.cpp
  server/uploaded_state_store.cpp
)

set(RWKV_CORE_GPU_SOURCES
  backend/model_backend.cu
  utils/sampling.cu
  miss/kernels.cu
  nora/kernels.cu
  ${PROJECT_SOURCE_DIR}/cuda/dense_ops_fp16.cu
  ${PROJECT_SOURCE_DIR}/cuda/elementwise_sparse_fp16.cu
  ${PROJECT_SOURCE_DIR}/cuda/wkv_fp16.cu
  ${PROJECT_SOURCE_DIR}/cuda/wkv_fp32.cu
  ${PROJECT_SOURCE_DIR}/quant/kernels/w8a16.cu
  ${PROJECT_SOURCE_DIR}/quant/kernels/asym_a16.cu
)

add_library(rwkv_infer_core STATIC
  ${RWKV_CORE_HOST_SOURCES}
  ${RWKV_CORE_GPU_SOURCES}
)
add_library(rwkv::backend ALIAS rwkv_infer_core)

target_link_libraries(rwkv_infer_core PUBLIC
  CUDA::cublas
  CUDA::cublasLt
  ${RWKV_JSON_TARGET}
  ${RWKV_SQLITE_TARGET}
  OpenSSL::Crypto
)

target_include_directories(rwkv_infer_core
  PUBLIC ${PROJECT_SOURCE_DIR}/include
  PRIVATE
    ${PROJECT_SOURCE_DIR}/cuda
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/src/utils
    ${PROJECT_SOURCE_DIR}/quant/format
    ${PROJECT_SOURCE_DIR}/quant/kernels
)

target_compile_definitions(rwkv_infer_core PRIVATE
  _IO_FP16_
  RWKV_SAMPLING_NO_TORCH
)

set_property(TARGET rwkv_infer_core PROPERTY CUDA_RUNTIME_LIBRARY Shared)
rwkv_optimize_backend_target(rwkv_infer_core)

if(RWKV_BUILD_SERVER)
  if(Drogon_FOUND)
    add_executable(rwkv_infer_server
      app/server_main.cpp
      server/api_service.cpp
      server/router/adapter_routes.cpp
      server/router/batch_routes.cpp
      server/router/chat_routes.cpp
      server/router/dynamic_routes.cpp
      server/router/generation_helpers.cpp
      server/router/http_helpers.cpp
      server/router/legacy_routes.cpp
      server/router/model_routes.cpp
      server/router/server_routes.cpp
      server/router/session_routes.cpp
      server/router/token_routes.cpp
      server/router/translation_routes.cpp
      server/router/uploaded_state_routes.cpp
      server/gpu_telemetry.cpp
      server/model_router.cpp
    )
    target_link_libraries(rwkv_infer_server PRIVATE
      rwkv::backend
      Drogon::Drogon
      rwkv::version
    )
    if(UNIX AND NOT APPLE)
      target_link_libraries(rwkv_infer_server PRIVATE ${CMAKE_DL_LIBS})
    endif()
    rwkv_optimize_target(rwkv_infer_server)
    rwkv_strip_release_binary(rwkv_infer_server)
    rwkv_configure_runtime_bundle(rwkv_infer_server
      ASSETS ${PROJECT_SOURCE_DIR}/assets/rwkv_vocab_v20230424.txt
    )
  else()
    message(WARNING "Drogon not found. 'rwkv_infer_server' (OpenAI HTTP Server) will not be built.")
  endif()
endif()
