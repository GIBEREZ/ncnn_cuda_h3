# Build the VP8/VP9 decoders and VP9 encoder with the MSVC DLL runtime.
cmake_minimum_required(VERSION 3.18)
set(ENV{PATH} "${msys};$ENV{PATH}")
execute_process(COMMAND "${msys}/cygpath.exe" -u "${src}/configure"
    OUTPUT_VARIABLE configure OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE status)
if(status OR NOT configure)
    message(FATAL_ERROR "Could not convert the libvpx source path with MSYS2")
endif()
execute_process(COMMAND "${msys}/bash.exe" --noprofile --norc "${configure}"
    "--target=x86_64-win64-vs${vs}" --as=nasm --disable-examples --disable-tools
    --disable-docs --disable-unit-tests --disable-shared --disable-vp8-encoder
    RESULT_VARIABLE status)
if(status)
    message(FATAL_ERROR "libvpx configuration failed. Check config.log in the libvpx build directory.")
endif()
execute_process(COMMAND "${msys}/make.exe" "-j${jobs}" dist RESULT_VARIABLE status)
if(status)
    message(FATAL_ERROR "libvpx Visual Studio project generation failed")
endif()
execute_process(COMMAND "${msbuild}" vpx.vcxproj -nologo -v:minimal
    -p:Platform=x64 -p:Configuration=Release -p:WholeProgramOptimization=false
    -p:MultiProcessorCompilation=true "-p:CL_MPCount=${jobs}" -p:WindowsTargetPlatformVersion=10.0
    RESULT_VARIABLE status)
if(status)
    message(FATAL_ERROR "libvpx MSBuild failed")
endif()
file(MAKE_DIRECTORY "${prefix}/lib")
configure_file(x64/Release/vpxmd.lib "${prefix}/lib/vpx.lib" COPYONLY)
file(COPY "${src}/vpx" DESTINATION "${prefix}/include" FILES_MATCHING PATTERN "*.h" PATTERN "internal" EXCLUDE)
