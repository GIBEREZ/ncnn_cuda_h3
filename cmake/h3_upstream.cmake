# SPDX-License-Identifier: Apache-2.0
# Import only portable H3 units. A quoted include searches the source's own
# directory first, so compiling upstream .cpp files in place would pull in
# Vulkan's models.h, runtime.h and pipeline.h ahead of our CUDA headers.
set(H3_UPSTREAM_DIR "${PROJECT_SOURCE_DIR}/ncnn_vulkan_h3" CACHE PATH
    "Read-only checkout of nihui/h3-ncnn-vulkan")
if(NOT EXISTS "${H3_UPSTREAM_DIR}/src/h3_config.h")
    message(FATAL_ERROR "Missing H3 sources. Run git submodule update --init -- ncnn_vulkan_h3 "
        "or set H3_UPSTREAM_DIR to a compatible h3-ncnn-vulkan checkout.")
endif()

set(H3_SHARED_BACKEND safetensors.cpp scheduler.cpp vae_encoder.cpp vae_tiles.cpp)
set(H3_SHARED_MEDIA audio_io.cpp matroska_input.cpp video_io.cpp webm_video.cpp)
set(H3_SHARED_APP audio_vae.cpp image_io.cpp reference_input.cpp text_encoder.cpp
    tokenizer.cpp vae.cpp vision.cpp)
set(H3_SHARED_HEADERS
    artifact_hash.h audio_io.h audio_vae.h condition_tables.h filesystem_utils.h
    h3_config.h image_io.h jpeg_image.h matroska_input.h media_codec.h png_image.h
    reference_input.h safetensors.h scheduler.h snake.h text_encoder.h tokenizer.h
    transformer.h vae.h vae_encoder.h vae_tiles.h video_io.h vision.h vpx_video.h
    webm_video.h webp_image.h)

# A new allowlist gets a fresh include directory, so a removed header cannot
# shadow its CUDA replacement on incremental builds.
string(SHA256 h3_header_hash "${H3_SHARED_HEADERS}")
string(SUBSTRING "${h3_header_hash}" 0 8 h3_header_hash)
set(H3_SHARED_DIR "${PROJECT_BINARY_DIR}/h3-shared-${h3_header_hash}")
foreach(name IN LISTS H3_SHARED_BACKEND H3_SHARED_MEDIA H3_SHARED_APP H3_SHARED_HEADERS)
    set(source "${H3_UPSTREAM_DIR}/src/${name}")
    if(EXISTS "${PROJECT_SOURCE_DIR}/src/${name}")
        message(FATAL_ERROR "Duplicate H3 source: src/${name} is already imported from upstream")
    endif()
    if(name STREQUAL "webm_video.cpp")
        # Keep the muxer's application metadata accurate in the build copy.
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source}")
        file(READ "${source}" muxer)
        string(REPLACE "set_writing_app(\"h3-ncnn-vulkan\")" "set_writing_app(\"ncnn_cuda_h3\")" muxer "${muxer}")
        if(NOT muxer MATCHES "set_writing_app\\(\"ncnn_cuda_h3\"\\)")
            message(FATAL_ERROR "Upstream WebM metadata changed. Check the CUDA writing_app override.")
        endif()
        file(CONFIGURE OUTPUT "${H3_SHARED_DIR}/${name}" CONTENT "${muxer}" @ONLY)
    else()
        configure_file("${source}" "${H3_SHARED_DIR}/${name}" COPYONLY)
    endif()
endforeach()
foreach(group IN ITEMS H3_SHARED_BACKEND H3_SHARED_MEDIA H3_SHARED_APP)
    list(TRANSFORM ${group} PREPEND "${H3_SHARED_DIR}/")
endforeach()
message(STATUS "H3 shared sources: ${H3_UPSTREAM_DIR}/src (CUDA backend)")
