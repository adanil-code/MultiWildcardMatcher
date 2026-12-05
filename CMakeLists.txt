cmake_minimum_required(VERSION 3.16)

# -------------------------------------------------------------------------------------
# Target CPU Architecture Selection (x64 or arm64; empty defaults to host CPU)
# Configured after host detection (LANGUAGES NONE) and before enable_language(CXX) so
# cross-compilers, Clang target triples, and macOS -arch flags apply to all probes.
# -------------------------------------------------------------------------------------
set(TARGET_ARCH "" CACHE STRING "Target CPU architecture (x64, arm64; empty = host default)")
set_property(CACHE TARGET_ARCH PROPERTY STRINGS "" "x64" "arm64")

project(
    MultiWildcardMatcher
    VERSION 1.0.0
    LANGUAGES NONE
)

# Normalize host CPU architecture (x64 on x86_64/AMD64, arm64 on aarch64/arm64)
string(TOLOWER "${CMAKE_HOST_SYSTEM_PROCESSOR}" _HOST_PROC_LOWER)
if(_HOST_PROC_LOWER MATCHES "^(x86_64|amd64|x64)$")
    set(_HOST_ARCH "x64")
elseif(_HOST_PROC_LOWER MATCHES "^(aarch64|arm64)$")
    set(_HOST_ARCH "arm64")
else()
    set(_HOST_ARCH "${_HOST_PROC_LOWER}")
endif()

# Normalize requested target architecture (defaults to host CPU unless overridden by
# TARGET_ARCH, an external CMAKE_TOOLCHAIN_FILE, or Visual Studio -A platform)
string(TOLOWER "${TARGET_ARCH}" _REQ_ARCH_LOWER)
if(_REQ_ARCH_LOWER STREQUAL "" OR _REQ_ARCH_LOWER STREQUAL "auto" OR _REQ_ARCH_LOWER STREQUAL "native")
    set(_DETECTED_PROC "")
    if(DEFINED CMAKE_TOOLCHAIN_FILE AND CMAKE_SYSTEM_PROCESSOR)
        set(_DETECTED_PROC "${CMAKE_SYSTEM_PROCESSOR}")
    elseif(CMAKE_GENERATOR_PLATFORM)
        set(_DETECTED_PROC "${CMAKE_GENERATOR_PLATFORM}")
    endif()

    if(_DETECTED_PROC)
        string(TOLOWER "${_DETECTED_PROC}" _DETECTED_PROC_LOWER)
        if(_DETECTED_PROC_LOWER MATCHES "^(x86_64|amd64|x64)$")
            set(_RESOLVED_ARCH "x64")
        elseif(_DETECTED_PROC_LOWER MATCHES "^(aarch64|arm64|arm64ec)$")
            set(_RESOLVED_ARCH "arm64")
        else()
            set(_RESOLVED_ARCH "${_DETECTED_PROC_LOWER}")
        endif()
    else()
        set(_RESOLVED_ARCH "${_HOST_ARCH}")
    endif()
elseif(_REQ_ARCH_LOWER MATCHES "^(x86_64|amd64|x64)$")
    set(_RESOLVED_ARCH "x64")
elseif(_REQ_ARCH_LOWER MATCHES "^(aarch64|arm64)$")
    set(_RESOLVED_ARCH "arm64")
else()
    message(FATAL_ERROR "Unsupported TARGET_ARCH='${TARGET_ARCH}'. Supported values: x64 (x86_64), arm64 (aarch64).")
endif()

if(NOT DEFINED CMAKE_TOOLCHAIN_FILE)
    if(APPLE)
        # Preserve explicit universal CMAKE_OSX_ARCHITECTURES when TARGET_ARCH was not requested
        if(NOT CMAKE_OSX_ARCHITECTURES OR NOT _REQ_ARCH_LOWER STREQUAL "")
            if(_RESOLVED_ARCH STREQUAL "arm64")
                set(CMAKE_OSX_ARCHITECTURES "arm64" CACHE STRING "macOS target architecture" FORCE)
                set(CMAKE_SYSTEM_PROCESSOR "arm64")
            elseif(_RESOLVED_ARCH STREQUAL "x64")
                set(CMAKE_OSX_ARCHITECTURES "x86_64" CACHE STRING "macOS target architecture" FORCE)
                set(CMAKE_SYSTEM_PROCESSOR "x86_64")
            endif()
        endif()
    elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT _RESOLVED_ARCH STREQUAL _HOST_ARCH)
        if(_RESOLVED_ARCH STREQUAL "arm64")
            set(_TARGET_TRIPLE "aarch64-linux-gnu")
            set(_TARGET_PROC   "aarch64")
            set(_CROSS_PKG_HINT "g++-aarch64-linux-gnu")
        elseif(_RESOLVED_ARCH STREQUAL "x64")
            set(_TARGET_TRIPLE "x86_64-linux-gnu")
            set(_TARGET_PROC   "x86_64")
            set(_CROSS_PKG_HINT "g++-x86-64-linux-gnu")
        endif()

        set(CMAKE_SYSTEM_PROCESSOR "${_TARGET_PROC}")
        set(CMAKE_CROSSCOMPILING TRUE)

        # Inspect requested compiler (CLI -DCMAKE_CXX_COMPILER or environment CXX)
        set(_EFFECTIVE_CXX "${CMAKE_CXX_COMPILER}")
        if(NOT _EFFECTIVE_CXX AND DEFINED ENV{CXX})
            set(_EFFECTIVE_CXX "$ENV{CXX}")
        endif()
        get_filename_component(_EFFECTIVE_CXX_NAME "${_EFFECTIVE_CXX}" NAME)

        if(_EFFECTIVE_CXX_NAME MATCHES "^clang\\+\\+")
            # Clang is multi-target: drive cross-compilation via --target=<triple>
            if(NOT CMAKE_CXX_COMPILER_TARGET)
                set(CMAKE_CXX_COMPILER_TARGET "${_TARGET_TRIPLE}")
            endif()
        elseif(NOT _EFFECTIVE_CXX OR _EFFECTIVE_CXX_NAME MATCHES "^(g\\+\\+|c\\+\\+)(-[0-9]+)?$")
            # Host g++ is single-target: switch automatically to the matching GNU cross-compiler
            set(_CROSS_CXX_NAMES "${_TARGET_TRIPLE}-g++")
            if(_EFFECTIVE_CXX_NAME MATCHES "^g\\+\\+(-[0-9]+)$")
                list(PREPEND _CROSS_CXX_NAMES "${_TARGET_TRIPLE}-g++${CMAKE_MATCH_1}")
            endif()

            find_program(_CROSS_CXX_PATH NAMES ${_CROSS_CXX_NAMES})
            if(NOT _CROSS_CXX_PATH)
                message(FATAL_ERROR
                    "Cross-compiling for ${_RESOLVED_ARCH} (${_TARGET_TRIPLE}) on ${_HOST_ARCH} Linux "
                    "requires ${_TARGET_TRIPLE}-g++ (or Clang with -DCMAKE_CXX_COMPILER=clang++).\n"
                    "Install on Debian/Ubuntu: sudo apt install ${_CROSS_PKG_HINT}"
                )
            endif()
            set(CMAKE_CXX_COMPILER "${_CROSS_CXX_PATH}" CACHE FILEPATH "C++ compiler" FORCE)
        endif()
    endif()
endif()

# Persist canonical resolved target in cache (unless macOS multi-arch was explicitly set)
if(NOT (APPLE AND _REQ_ARCH_LOWER STREQUAL "" AND CMAKE_OSX_ARCHITECTURES MATCHES ";"))
    set(TARGET_ARCH "${_RESOLVED_ARCH}" CACHE STRING "Target CPU architecture (x64, arm64; empty = host default)" FORCE)
endif()

enable_language(CXX)

message(STATUS "Target CPU architecture: ${_RESOLVED_ARCH} (host: ${_HOST_ARCH}, compiler: ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION})")

include(CheckCXXCompilerFlag)
include(CheckCXXSourceCompiles)
include(CheckIPOSupported)

# -------------------------------------------------------------------------------------
# Build Configuration & C++20 Standard
# -------------------------------------------------------------------------------------
if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type (Release, Debug, RelWithDebInfo)" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Direct binary outputs to build/bin
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

option(ENABLE_LTO "Enable Link-Time Optimization (IPO/LTO) in Release builds" ON)

# -------------------------------------------------------------------------------------
# Executable Target
# -------------------------------------------------------------------------------------
add_executable(
    wild_card_matcher_test
    "${CMAKE_CURRENT_SOURCE_DIR}/test/wild_card_matcher_test.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/test/wild_card_matcher_test.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/test/wild_card_matcher_correctness_test.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/wild_card_nfa/wild_card_nfa.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/wild_card_nfa/wild_card_nfa_platform.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/wild_card_nfa/wild_card_nfa_simd.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/wild_card_nfa/wild_card_nfa_vm_backend.inl"
)

target_include_directories(
    wild_card_matcher_test
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/wild_card_nfa"
        "${CMAKE_CURRENT_SOURCE_DIR}/test"
)

# Concurrency / Threading primitives
find_package(Threads REQUIRED)
target_link_libraries(
    wild_card_matcher_test
    PRIVATE
        Threads::Threads
)

# -------------------------------------------------------------------------------------
# Portable Performance Optimization Flags (x86-64 without AVX & ARM64)
# No global AVX/AVX2/AVX-512/-march=native flags are set; runtime CPUID/ISA dispatch
# selects SIMD kernels dynamically so one binary runs safely on all x86-64 and ARM64 CPUs.
# -------------------------------------------------------------------------------------
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(
        wild_card_matcher_test
        PRIVATE
            -Wall
            -Wextra
            # Silence ABI warnings when passing/returning SIMD vectors across target-dispatched kernels
            -Wno-psabi
            -fvisibility=hidden
            -fvisibility-inlines-hidden
            $<$<CONFIG:Release>:-O3>
            $<$<CONFIG:Release>:-fomit-frame-pointer>
            $<$<CONFIG:RelWithDebInfo>:-O3>
            $<$<CONFIG:RelWithDebInfo>:-g>
            $<$<CONFIG:Debug>:-O0>
            $<$<CONFIG:Debug>:-g>
    )

    target_compile_definitions(
        wild_card_matcher_test
        PRIVATE
            $<$<OR:$<CONFIG:Release>,$<CONFIG:RelWithDebInfo>>:NDEBUG>
    )

    # Suppress GCC's hardware interference size warning (GCC 12+)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        check_cxx_compiler_flag("-Wno-interference-size" HAS_NO_INTERFERENCE_SIZE)
        if(HAS_NO_INTERFERENCE_SIZE)
            target_compile_options(wild_card_matcher_test PRIVATE -Wno-interference-size)
        endif()
    endif()

    # Allow aggressive inlining of non-interposed symbols on Linux/ELF (x86-64 and ARM64)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        check_cxx_compiler_flag("-fno-semantic-interposition" HAS_NO_SEMANTIC_INTERPOSITION)
        if(HAS_NO_SEMANTIC_INTERPOSITION)
            target_compile_options(
                wild_card_matcher_test
                PRIVATE
                    $<$<OR:$<CONFIG:Release>,$<CONFIG:RelWithDebInfo>>:-fno-semantic-interposition>
            )
        endif()
    endif()
endif()

# Linux thread affinity APIs & optional libatomic support (x86-64 and ARM64)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_compile_definitions(wild_card_matcher_test PRIVATE _GNU_SOURCE)

    set(CMAKE_REQUIRED_LIBRARIES atomic)
    check_cxx_source_compiles("int main() { return 0; }" HAS_LIBATOMIC)
    unset(CMAKE_REQUIRED_LIBRARIES)
    if(HAS_LIBATOMIC)
        target_link_libraries(wild_card_matcher_test PRIVATE atomic)
    endif()
endif()

# Interprocedural / Link-Time Optimization (LTO)
if(ENABLE_LTO)
    check_ipo_supported(
        RESULT ipo_supported
        OUTPUT ipo_error
    )
    if(ipo_supported)
        set_target_properties(
            wild_card_matcher_test
            PROPERTIES
                INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE
                INTERPROCEDURAL_OPTIMIZATION_RELWITHDEBINFO TRUE
        )
    else()
        message(STATUS "IPO/LTO disabled (LTO archiver not found for ${CMAKE_CXX_COMPILER_ID})")
    endif()
endif()