add_library(h3_backend STATIC
    memory_budget.cpp models.cpp runtime.cpp
    shape_memory.cpp weight_stream.cpp
    lora.cpp lora_residual.cpp
    dit_execution.cpp dit_memory.cpp tile_compute.cpp
    snake.cu temporal_encoder.cpp ${H3_SHARED_BACKEND})
set_target_properties(h3_backend PROPERTIES CUDA_ARCHITECTURES "${H3_CUDA_ARCHITECTURES}"
    CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS OFF)
target_include_directories(h3_backend PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
    "${H3_SHARED_DIR}"
    "${PROJECT_SOURCE_DIR}/ncnn-cuda/src/layer"
    "${PROJECT_SOURCE_DIR}/ncnn-cuda/src/layer/cuda")
target_link_libraries(h3_backend PUBLIC ncnn ncnn_cuda_lib CUDA::cudart CUDA::cublas CUDA::cublasLt
    ${CUDNN_LIBRARY} Threads::Threads)
if(WIN32)
    target_link_libraries(h3_backend PUBLIC psapi)
endif()
if(MSVC)
    target_compile_definitions(h3_backend PUBLIC NOMINMAX _CRT_SECURE_NO_WARNINGS)
    target_compile_options(h3_backend PUBLIC "$<$<COMPILE_LANGUAGE:CXX>:/utf-8;/Zc:__cplusplus>"
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/Zc:preprocessor>")
endif()

add_library(h3_media STATIC ${H3_SHARED_MEDIA})
set_target_properties(h3_media PROPERTIES CUDA_RESOLVE_DEVICE_SYMBOLS OFF)
target_link_libraries(h3_media PUBLIC h3_backend h3_codecs)

add_executable(ncnn_cuda_h3
    main.cpp job_stream.cpp pipeline.cpp
    "${PROJECT_SOURCE_DIR}/ncnn-cuda/tools/pnnx/src/json.cpp"
    condition_tables.cpp modulation_builder.cpp transformer.cpp
    ${H3_SHARED_APP})
target_include_directories(ncnn_cuda_h3 PRIVATE "${PROJECT_SOURCE_DIR}/ncnn-cuda/tools")
target_link_libraries(ncnn_cuda_h3 PRIVATE h3_media)
if(MSVC)
    # Deep unrolled diffusion graphs use recursive traversal in ncnn.
    target_link_options(ncnn_cuda_h3 PRIVATE "$<HOST_LINK:/STACK:16777216>")
    target_sources(ncnn_cuda_h3 PRIVATE windows.manifest)
endif()
install(TARGETS ncnn_cuda_h3 RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
