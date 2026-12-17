include_guard(GLOBAL)
include(GNUInstallDirs)
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_LIST_DIR}")
add_library(h3_codecs INTERFACE)

option(USE_SYSTEM_JPEG "build with system libjpeg" OFF)
option(USE_SYSTEM_ZLIB "build with system zlib" OFF)
option(USE_SYSTEM_PNG "build with system libpng" OFF)
option(USE_SYSTEM_WEBP "build with system libwebp" OFF)

if(USE_SYSTEM_PNG)
    set(USE_SYSTEM_ZLIB ON)
endif()

set(system_codecs "")
set(system_headers "")
if(USE_SYSTEM_JPEG)
    find_package(JPEG REQUIRED)
    list(APPEND system_codecs jpeg)
    list(APPEND system_headers jconfig.h jerror.h jmorecfg.h jpeglib.h)
endif()

if(USE_SYSTEM_PNG)
    find_package(PNG REQUIRED)
    list(APPEND system_codecs png)
    list(APPEND system_headers libpng libpng16 png.h pngconf.h pnglibconf.h)
endif()

if(USE_SYSTEM_WEBP)
    find_package(WebP REQUIRED)
    list(APPEND system_codecs webp)
    list(APPEND system_headers webp)
endif()

if(USE_SYSTEM_ZLIB)
    find_package(ZLIB REQUIRED)
    list(APPEND system_codecs zlib)
    list(APPEND system_headers zconf.h zlib.h)
endif()

list(JOIN system_codecs "-" system_codec_suffix)
set(H3_MEDIA_PREFIX "" CACHE PATH "Use an existing static media codec installation")
if(H3_MEDIA_PREFIX)
    set(codec_prefix "${H3_MEDIA_PREFIX}")
else()
    set(H3_CODEC_INSTALL_PREFIX "${CMAKE_CURRENT_BINARY_DIR}/deps-install" CACHE PATH "Bundled codec install prefix")
    set(codec_prefix "${H3_CODEC_INSTALL_PREFIX}")
    if(system_codec_suffix)
        set(codec_prefix "${codec_prefix}/system-${system_codec_suffix}")
    endif()
endif()

set(codec_libdir "${codec_prefix}/lib")
set(archive_prefix "${codec_libdir}/${CMAKE_STATIC_LIBRARY_PREFIX}")
set(archive_suffix "${CMAKE_STATIC_LIBRARY_SUFFIX}")
set(vpx_library "${archive_prefix}vpx${archive_suffix}")
set(opus_library "${archive_prefix}opus${archive_suffix}")
set(webm_library "${archive_prefix}webm${archive_suffix}")

set(bundled_codecs libvpx opus libwebm)
if(USE_SYSTEM_JPEG)
    set(jpeg_library JPEG::JPEG)
else()
    if(MSVC)
        set(jpeg_library "${archive_prefix}jpeg-static${archive_suffix}")
    else()
        set(jpeg_library "${archive_prefix}jpeg${archive_suffix}")
    endif()
    list(APPEND bundled_codecs libjpeg-turbo)
endif()

if(USE_SYSTEM_PNG)
    set(png_library PNG::PNG)
else()
    if(MSVC)
        set(png_library "${archive_prefix}libpng16_static${archive_suffix}")
    else()
        set(png_library "${archive_prefix}png${archive_suffix}")
    endif()
    list(APPEND bundled_codecs libpng)
endif()

if(USE_SYSTEM_WEBP)
    set(webp_libraries WebP::WebP)
else()
    if(MSVC)
        set(webp_libraries "${codec_libdir}/libwebpdecoder.lib" "${codec_libdir}/libsharpyuv.lib")
    else()
        set(webp_libraries "${archive_prefix}webpdecoder${archive_suffix}" "${archive_prefix}sharpyuv${archive_suffix}")
    endif()
    list(APPEND bundled_codecs libwebp)
endif()

if(USE_SYSTEM_ZLIB)
    set(zlib_library ZLIB::ZLIB)
else()
    if(MSVC)
        set(zlib_library "${archive_prefix}zlibstatic${archive_suffix}")
    else()
        set(zlib_library "${archive_prefix}z${archive_suffix}")
    endif()
    list(APPEND bundled_codecs zlib-ng)
endif()

set(DEPS_CODEC_LIBRARIES ${vpx_library} ${opus_library} ${webm_library}
    ${jpeg_library} ${png_library} ${webp_libraries} ${zlib_library})

if(H3_MEDIA_PREFIX)
    foreach(library IN LISTS DEPS_CODEC_LIBRARIES)
        if(NOT TARGET "${library}" AND NOT EXISTS "${library}")
            message(FATAL_ERROR "Missing static codec archive ${library}")
        endif()
    endforeach()
endif()

if(NOT H3_MEDIA_PREFIX)
    include(ExternalProject)
    set(H3_CODEC_SOURCE_DIR "" CACHE PATH "Directory containing the unpacked codec sources")
    option(H3_FETCH_CODECS "Fetch missing codec sources at their pinned revisions" ON)
    # Revisions from the H3 reference repository's submodule entries.
    function(h3_codec_source name repo revision)
        if(NOT name IN_LIST bundled_codecs)
            return()
        endif()
        set(source "")
        foreach(root IN ITEMS "${H3_CODEC_SOURCE_DIR}" "${CMAKE_CURRENT_LIST_DIR}")
            if(root AND (EXISTS "${root}/${name}/CMakeLists.txt" OR EXISTS "${root}/${name}/configure"))
                get_filename_component(source "${root}/${name}" ABSOLUTE)
                break()
            endif()
        endforeach()
        if(source)
            message(STATUS "Using local ${name}: ${source}")
            set(args SOURCE_DIR "${source}")
        elseif(H3_FETCH_CODECS)
            set(source "${CMAKE_CURRENT_BINARY_DIR}/codec-src/${name}")
            set(args SOURCE_DIR "${source}" URL "https://codeload.github.com/${repo}/tar.gz/${revision}"
                TLS_VERIFY ON)
            if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
                list(APPEND args DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
            endif()
        else()
            message(FATAL_ERROR "Missing ${name}. Set H3_CODEC_SOURCE_DIR, H3_MEDIA_PREFIX or enable H3_FETCH_CODECS.")
        endif()
        set(${name}_source_args "${args}" PARENT_SCOPE)
        set(${name}_source_dir "${source}" PARENT_SCOPE)
    endfunction()
    h3_codec_source(libvpx webmproject/libvpx 6df3ec34557879fff673706f4a1d9fbd0f3a6f0e)
    h3_codec_source(opus xiph/opus 22244de5a79bd1d6d623c32e72bf1954b56235be)
    h3_codec_source(libwebm webmproject/libwebm f2a982d748b80586ae53b89a2e6ebbc305848b8c)
    h3_codec_source(libjpeg-turbo libjpeg-turbo/libjpeg-turbo 7b4993786d856cbccabfc0ed2f923ba000e326cc)
    h3_codec_source(zlib-ng zlib-ng/zlib-ng 12731092979c6d07f42da27da673a9f6c7b13586)
    h3_codec_source(libpng pnggroup/libpng cd952f49f95bb27154ae77dbb103032d95f6e580)
    h3_codec_source(libwebp webmproject/libwebp 4fa21912338357f89e4fd51cf2368325b59e9bd9)

    set(H3_CODEC_JOBS 4 CACHE STRING "Parallel jobs per bundled codec build")
    set(codec_cmake_args
        -DCMAKE_INSTALL_PREFIX=<INSTALL_DIR>
        -DCMAKE_INSTALL_LIBDIR=lib
        -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}
        -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
        -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
        -DCMAKE_POLICY_VERSION_MINIMUM=3.5
        -DBUILD_SHARED_LIBS=OFF)
    if(CMAKE_GENERATOR MATCHES "^Ninja")
        list(APPEND codec_cmake_args "-DCMAKE_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}")
    endif()
    if(CMAKE_TOOLCHAIN_FILE)
        list(APPEND codec_cmake_args "-DCMAKE_TOOLCHAIN_FILE=${CMAKE_TOOLCHAIN_FILE}")
    elseif(CMAKE_CROSSCOMPILING)
        list(APPEND codec_cmake_args
            "-DCMAKE_SYSTEM_NAME=${CMAKE_SYSTEM_NAME}"
            "-DCMAKE_SYSTEM_PROCESSOR=${CMAKE_SYSTEM_PROCESSOR}")
    endif()
    if(APPLE)
        list(APPEND codec_cmake_args
            "-DCMAKE_OSX_ARCHITECTURES=${CMAKE_OSX_ARCHITECTURES}"
            "-DCMAKE_OSX_DEPLOYMENT_TARGET=${CMAKE_OSX_DEPLOYMENT_TARGET}")
    endif()
    set(codec_build_command "${CMAKE_COMMAND}" --build <BINARY_DIR> --config $<CONFIG>
        --parallel ${H3_CODEC_JOBS} --target install)

    # libvpx uses GNU make to generate a native Visual Studio project on Windows.
    if(MSVC)
        find_program(H3_MSYS_BASH NAMES bash.exe HINTS "$ENV{MSYS2_ROOT}/usr/bin"
            "C:/msys64/usr/bin" NO_SYSTEM_ENVIRONMENT_PATH REQUIRED)
        get_filename_component(msys_bin "${H3_MSYS_BASH}" DIRECTORY)
        foreach(tool cygpath make perl nasm)
            if(NOT EXISTS "${msys_bin}/${tool}.exe")
                message(FATAL_ERROR "Install ${tool} with MSYS2 pacman or provide H3_MEDIA_PREFIX.")
            endif()
        endforeach()
        if(CMAKE_VS_MSBUILD_COMMAND)
            set(H3_MSBUILD "${CMAKE_VS_MSBUILD_COMMAND}")
        else()
            get_filename_component(cl_bin "${CMAKE_C_COMPILER}" DIRECTORY)
            find_program(H3_MSBUILD NAMES MSBuild.exe HINTS
                "${cl_bin}/../../../../../../../MSBuild/Current/Bin" REQUIRED)
        endif()
        if(MSVC_VERSION GREATER_EQUAL 1950)
            set(vpx_vs 18)
        else()
            set(vpx_vs 17)
        endif()
        ExternalProject_Add(deps-libvpx
            ${libvpx_source_args}
            BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/libvpx"
            INSTALL_DIR "${codec_prefix}"
            CONFIGURE_COMMAND ""
            BUILD_COMMAND "${CMAKE_COMMAND}" "-Dsrc=<SOURCE_DIR>" "-Dprefix=<INSTALL_DIR>"
                "-Dmsys=${msys_bin}" "-Dmsbuild=${H3_MSBUILD}" "-Dvs=${vpx_vs}" "-Djobs=${H3_CODEC_JOBS}"
                -P "${CMAKE_CURRENT_LIST_DIR}/build_vpx_msvc.cmake"
            BUILD_BYPRODUCTS "${vpx_library}"
            INSTALL_COMMAND "")
    else()
    find_program(H3_MAKE NAMES gmake make REQUIRED)
    find_program(H3_SH NAMES sh REQUIRED)
    set(vpx_configure "${libvpx_source_dir}/configure")
    set(vpx_prefix "${codec_prefix}")
    set(vpx_target "")
    if(MINGW)
        set(vpx_target --target=x86_64-win64-gcc)
        if(CMAKE_HOST_WIN32)
            find_program(H3_CYGPATH NAMES cygpath REQUIRED)
            execute_process(COMMAND "${H3_CYGPATH}" -u "${vpx_configure}"
                OUTPUT_VARIABLE vpx_configure OUTPUT_STRIP_TRAILING_WHITESPACE)
            execute_process(COMMAND "${H3_CYGPATH}" -u "${vpx_prefix}"
                OUTPUT_VARIABLE vpx_prefix OUTPUT_STRIP_TRAILING_WHITESPACE)
            if(NOT vpx_configure OR NOT vpx_prefix)
                message(FATAL_ERROR "Could not convert the libvpx paths for the MSYS2 shell")
            endif()
        endif()
    elseif(APPLE AND CMAKE_OSX_ARCHITECTURES MATCHES "^(x86_64|arm64)$")
        set(vpx_target --target=${CMAKE_OSX_ARCHITECTURES}-darwin20-gcc)
    endif()
    ExternalProject_Add(deps-libvpx
        ${libvpx_source_args}
        BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/libvpx"
        INSTALL_DIR "${codec_prefix}"
        CONFIGURE_COMMAND "${CMAKE_COMMAND}" -E env
            "CC=${CMAKE_C_COMPILER}" "CXX=${CMAKE_CXX_COMPILER}" "AR=${CMAKE_AR}"
            "${H3_SH}" "${vpx_configure}" "--prefix=${vpx_prefix}" "--libdir=${vpx_prefix}/lib" ${vpx_target}
            --enable-pic --disable-shared --disable-examples --disable-tools --disable-docs --disable-unit-tests
        BUILD_COMMAND "${H3_MAKE}" -j ${H3_CODEC_JOBS} install
        BUILD_BYPRODUCTS "${vpx_library}"
        INSTALL_COMMAND "")
    endif()

    # Build libopus and libwebm for WebM and Matroska.
    ExternalProject_Add(deps-opus
        ${opus_source_args}
        BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/opus"
        INSTALL_DIR "${codec_prefix}"
        CMAKE_ARGS ${codec_cmake_args}
            -DOPUS_BUILD_TESTING=OFF
            -DBUILD_TESTING=OFF
            -DOPUS_BUILD_PROGRAMS=OFF
        BUILD_COMMAND ${codec_build_command}
        BUILD_BYPRODUCTS "${opus_library}"
        INSTALL_COMMAND "")

    string(JOIN " " webm_cxx_flags "${CMAKE_CXX_FLAGS}" ${h3_cxx_options})
    ExternalProject_Add(deps-libwebm
        ${libwebm_source_args}
        BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/libwebm"
        INSTALL_DIR "${codec_prefix}"
        CMAKE_ARGS ${codec_cmake_args}
            "-DCMAKE_CXX_FLAGS:STRING=${webm_cxx_flags}"
            -DENABLE_WEBMTS=OFF
            -DENABLE_WEBMINFO=OFF
            -DENABLE_SAMPLE_PROGRAMS=OFF
            -DENABLE_TESTS=OFF
        BUILD_COMMAND ${codec_build_command}
        BUILD_BYPRODUCTS "${webm_library}"
        INSTALL_COMMAND "")

    if(NOT USE_SYSTEM_JPEG)
        ExternalProject_Add(deps-libjpeg-turbo
            ${libjpeg-turbo_source_args}
            BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/libjpeg-turbo"
            INSTALL_DIR "${codec_prefix}"
            CMAKE_ARGS ${codec_cmake_args}
                -DENABLE_SHARED=OFF
                -DENABLE_STATIC=ON
                -DWITH_CRT_DLL=ON
                -DWITH_TURBOJPEG=OFF
                -DWITH_TOOLS=OFF
                -DWITH_TESTS=OFF
            BUILD_COMMAND ${codec_build_command}
            BUILD_BYPRODUCTS "${jpeg_library}"
            INSTALL_COMMAND "")
    endif()

    if(NOT USE_SYSTEM_ZLIB)
        ExternalProject_Add(deps-zlib-ng
            ${zlib-ng_source_args}
            BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/zlib-ng"
            INSTALL_DIR "${codec_prefix}"
            CMAKE_ARGS ${codec_cmake_args}
                -DZLIB_COMPAT=ON
                -DBUILD_TESTING=OFF
            BUILD_COMMAND ${codec_build_command}
            BUILD_BYPRODUCTS "${zlib_library}"
            INSTALL_COMMAND "")
    endif()

    if(NOT USE_SYSTEM_PNG)
        if(USE_SYSTEM_ZLIB)
            set(png_zlib_args -DZLIB_INCLUDE_DIR=${ZLIB_INCLUDE_DIRS} -DZLIB_LIBRARY=${ZLIB_LIBRARIES})
            set(png_dependencies "")
        else()
            set(png_zlib_args "-DZLIB_INCLUDE_DIR=${codec_prefix}/include" "-DZLIB_LIBRARY=${zlib_library}")
            set(png_dependencies deps-zlib-ng)
        endif()
        ExternalProject_Add(deps-libpng
            ${libpng_source_args}
            BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/libpng"
            INSTALL_DIR "${codec_prefix}"
            CMAKE_ARGS ${codec_cmake_args}
                -DPNG_SHARED=OFF
                -DPNG_STATIC=ON
                -DPNG_TESTS=OFF
                -DPNG_TOOLS=OFF
                ${png_zlib_args}
            DEPENDS ${png_dependencies}
            BUILD_COMMAND ${codec_build_command}
            BUILD_BYPRODUCTS "${png_library}"
            INSTALL_COMMAND "")
    endif()

    if(NOT USE_SYSTEM_WEBP)
        ExternalProject_Add(deps-libwebp
            ${libwebp_source_args}
            BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/libwebp"
            INSTALL_DIR "${codec_prefix}"
            CMAKE_ARGS ${codec_cmake_args}
                -DWEBP_BUILD_CWEBP=OFF
                -DWEBP_BUILD_DWEBP=OFF
                -DWEBP_BUILD_GIF2WEBP=OFF
                -DWEBP_BUILD_IMG2WEBP=OFF
                -DWEBP_BUILD_VWEBP=OFF
                -DWEBP_BUILD_ANIM_UTILS=OFF
                -DWEBP_BUILD_WEBPINFO=OFF
                -DWEBP_BUILD_WEBPMUX=OFF
                -DWEBP_BUILD_EXTRAS=OFF
            BUILD_COMMAND ${codec_build_command}
            BUILD_BYPRODUCTS ${webp_libraries}
            INSTALL_COMMAND "")
    endif()

    add_custom_target(h3_build_codecs)
    add_dependencies(h3_codecs h3_build_codecs)
    foreach(codec IN LISTS bundled_codecs)
        add_dependencies(h3_build_codecs deps-${codec})
        foreach(notice LICENSE LICENSE.md LICENSE.txt LICENSE.TXT LICENSE.MIT COPYING COPYING.md PATENTS PATENTS.TXT NOTICE README.ijg)
            install(FILES "${${codec}_source_dir}/${notice}" DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/h3-ncnn-cuda
                RENAME "${codec}-${notice}" OPTIONAL)
        endforeach()
    endforeach()
endif()

set(codec_includes "${codec_prefix}/include")
if(H3_MEDIA_PREFIX AND system_codec_suffix)
    # Keep bundled headers for the libraries linked from this prefix.
    set(codec_includes "${CMAKE_CURRENT_BINARY_DIR}/codec-include/system-${system_codec_suffix}")
    set(exclude_headers "")
    foreach(header IN LISTS system_headers)
        list(APPEND exclude_headers PATTERN "${header}" EXCLUDE)
    endforeach()
    file(COPY "${codec_prefix}/include/" DESTINATION "${codec_includes}" ${exclude_headers})
endif()

target_include_directories(h3_codecs SYSTEM INTERFACE "${codec_includes}" "${codec_includes}/webm")
target_link_libraries(h3_codecs INTERFACE ${DEPS_CODEC_LIBRARIES})
install(DIRECTORY "${codec_prefix}/licenses/"
    DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/h3-ncnn-cuda OPTIONAL)
