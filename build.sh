#!/bin/bash

# Exit immediately if a command exits with a non-zero status
set -e

# Detect host OS and normalize host CPU architecture (x64 default on x64, arm64 default on ARM64)
HOST_OS="$(uname -s)"
RAW_HOST_ARCH="$(uname -m)"
case "$RAW_HOST_ARCH" in
    x86_64|amd64|x64)
        HOST_ARCH="x64"
        ;;
    aarch64|arm64)
        HOST_ARCH="arm64"
        ;;
    *)
        HOST_ARCH="$RAW_HOST_ARCH"
        ;;
esac

# Default configuration values
BUILD_TYPE="Release"
CLEAN_BUILD=false
TARGET_ARCH="$HOST_ARCH"

# Default compiler by platform (clang++ on macOS, g++ on Linux)
if [ "$HOST_OS" = "Darwin" ]; then
    COMPILER="clang++"
else
    COMPILER="g++"
fi

# Capture the exact directory where this script resides (portable across macOS and Linux)
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="$SCRIPT_DIR/build"

# 0. Clean in-source cache if it exists (prevents configuration pollution)
if [ -f "$SCRIPT_DIR/CMakeCache.txt" ] || [ -d "$SCRIPT_DIR/CMakeFiles" ]; then
    echo "Cleaning in-source CMake cache to prevent build pollution..."
    rm -f "$SCRIPT_DIR/CMakeCache.txt"
    rm -rf "$SCRIPT_DIR/CMakeFiles"
fi

# 1. Parse Command Line Arguments
while [[ "$#" -gt 0 ]]; do
    case $1 in
        -a|--arch)
            if [ $# -lt 2 ] || [ -z "$2" ]; then
                echo "Error: --arch requires a value (x64/arm64)"
                exit 1
            fi
            case "$(printf '%s' "$2" | tr '[:upper:]' '[:lower:]')" in
                x64|x86_64|amd64)
                    TARGET_ARCH="x64"
                    ;;
                arm64|aarch64)
                    TARGET_ARCH="arm64"
                    ;;
                *)
                    echo "Error: Unsupported target architecture '$2' (supported: x64, arm64)"
                    exit 1
                    ;;
            esac
            shift 2
            ;;
        -c|--clean)
            CLEAN_BUILD=true
            shift
            ;;
        -t|--type)
            if [ $# -lt 2 ] || [ -z "$2" ]; then
                echo "Error: --type requires a value (Release/Debug/RelWithDebInfo)"
                exit 1
            fi
            BUILD_TYPE="$2"
            shift 2
            ;;
        --compiler)
            if [ $# -lt 2 ] || [ -z "$2" ]; then
                echo "Error: --compiler requires a value (g++/clang++)"
                exit 1
            fi
            COMPILER="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: ./build.sh [OPTIONS]"
            echo "Options:"
            echo "  -a, --arch      Target CPU architecture (x64, arm64) [Default: host CPU ($HOST_ARCH)]"
            echo "  -c, --clean     Wipe build directory before starting"
            echo "  -t, --type      Build type (Release/Debug/RelWithDebInfo) [Default: Release]"
            echo "  --compiler      Compiler choice (g++, clang++, or cross-compiler) [Default: clang++ on macOS, g++ on Linux]"
            echo "  -h, --help      Display this help message"
            exit 0
            ;;
        *)
            echo "Error: Unknown parameter: $1"
            exit 1
            ;;
    esac
done

# 2. Resolve toolchain & CMake arguments for native or cross-target builds
IS_CROSS=false
if [ "$TARGET_ARCH" != "$HOST_ARCH" ]; then
    IS_CROSS=true
fi

RESOLVED_COMPILER="$COMPILER"
TARGET_TRIPLE=""
QEMU_BIN=""
QEMU_SYSROOT=""

CMAKE_ARGS=(
    "-DCMAKE_BUILD_TYPE=$BUILD_TYPE"
    "-DTARGET_ARCH=$TARGET_ARCH"
)

if [ "$HOST_OS" = "Darwin" ]; then
    if [ "$TARGET_ARCH" = "arm64" ]; then
        CMAKE_ARGS+=("-DCMAKE_OSX_ARCHITECTURES=arm64")
    elif [ "$TARGET_ARCH" = "x64" ]; then
        CMAKE_ARGS+=("-DCMAKE_OSX_ARCHITECTURES=x86_64")
    fi
    CMAKE_ARGS+=("-DCMAKE_CXX_COMPILER=$RESOLVED_COMPILER")
elif [ "$HOST_OS" = "Linux" ] && [ "$IS_CROSS" = true ]; then
    if [ "$TARGET_ARCH" = "arm64" ]; then
        TARGET_TRIPLE="aarch64-linux-gnu"
        TARGET_PROC="aarch64"
        CROSS_PKG_HINT="g++-aarch64-linux-gnu"
        QEMU_BIN="qemu-aarch64"
        QEMU_SYSROOT="/usr/aarch64-linux-gnu"
    else
        TARGET_TRIPLE="x86_64-linux-gnu"
        TARGET_PROC="x86_64"
        CROSS_PKG_HINT="g++-x86-64-linux-gnu"
        QEMU_BIN="qemu-x86_64"
        QEMU_SYSROOT="/usr/x86_64-linux-gnu"
    fi

    CMAKE_ARGS+=(
        "-DCMAKE_SYSTEM_NAME=Linux"
        "-DCMAKE_SYSTEM_PROCESSOR=$TARGET_PROC"
    )

    COMPILER_BASE="$(basename "$COMPILER")"
    case "$COMPILER_BASE" in
        clang++*)
            # Multi-target Clang cross-compilation via --target=<triple>
            if ! command -v "$COMPILER" >/dev/null 2>&1; then
                echo "Error: Compiler '$COMPILER' not found in PATH."
                exit 1
            fi
            CMAKE_ARGS+=(
                "-DCMAKE_CXX_COMPILER=$COMPILER"
                "-DCMAKE_CXX_COMPILER_TARGET=$TARGET_TRIPLE"
            )
            ;;
        g++|c++|g++-[0-9]*)
            # Host g++ is single-target; automatically switch to the matching GNU cross-compiler
            if [ "$COMPILER_BASE" != "g++" ] && [ "$COMPILER_BASE" != "c++" ]; then
                GCC_SUFFIX="${COMPILER_BASE#g++}"
                if command -v "${TARGET_TRIPLE}-g++${GCC_SUFFIX}" >/dev/null 2>&1; then
                    RESOLVED_COMPILER="${TARGET_TRIPLE}-g++${GCC_SUFFIX}"
                else
                    RESOLVED_COMPILER="${TARGET_TRIPLE}-g++"
                fi
            else
                RESOLVED_COMPILER="${TARGET_TRIPLE}-g++"
            fi

            if ! command -v "$RESOLVED_COMPILER" >/dev/null 2>&1; then
                echo "Error: Cross-compiler '$RESOLVED_COMPILER' not found in PATH."
                echo "Install on Debian/Ubuntu: sudo apt install $CROSS_PKG_HINT"
                exit 1
            fi
            CMAKE_ARGS+=("-DCMAKE_CXX_COMPILER=$RESOLVED_COMPILER")
            ;;
        *)
            # Explicit user-provided cross-compiler (e.g., aarch64-linux-gnu-g++)
            if ! command -v "$COMPILER" >/dev/null 2>&1; then
                echo "Error: Compiler '$COMPILER' not found in PATH."
                exit 1
            fi
            CMAKE_ARGS+=("-DCMAKE_CXX_COMPILER=$COMPILER")
            ;;
    esac
else
    CMAKE_ARGS+=("-DCMAKE_CXX_COMPILER=$RESOLVED_COMPILER")
fi

# 3. Wipe old build folder if a clean build was requested or target/compiler changed
if [ "$CLEAN_BUILD" = true ]; then
    echo "Wiping build directory..."
    rm -rf "$BUILD_DIR"
elif [ -f "$BUILD_DIR/CMakeCache.txt" ]; then
    CACHED_ARCH="$(grep -E '^TARGET_ARCH:[^=]*=' "$BUILD_DIR/CMakeCache.txt" 2>/dev/null | head -n 1 | cut -d= -f2- || true)"
    CACHED_COMPILER="$(grep -E '^CMAKE_CXX_COMPILER:[^=]*=' "$BUILD_DIR/CMakeCache.txt" 2>/dev/null | head -n 1 | cut -d= -f2- || true)"
    RESOLVED_COMPILER_PATH="$(command -v "$RESOLVED_COMPILER" 2>/dev/null || echo "$RESOLVED_COMPILER")"

    COMPILER_CHANGED=false
    if [ -n "$CACHED_COMPILER" ]; then
        case "$RESOLVED_COMPILER" in
            */*)
                if [ "$CACHED_COMPILER" != "$RESOLVED_COMPILER" ]; then
                    COMPILER_CHANGED=true
                fi
                ;;
            *)
                if [ "$CACHED_COMPILER" != "$RESOLVED_COMPILER_PATH" ] && \
                   [ "$(basename "$CACHED_COMPILER")" != "$RESOLVED_COMPILER" ]; then
                    COMPILER_CHANGED=true
                fi
                ;;
        esac
    fi

    if [ "$CACHED_ARCH" != "$TARGET_ARCH" ] || [ "$COMPILER_CHANGED" = true ]; then
        echo "Target or compiler changed (cached: arch='${CACHED_ARCH:-unknown}', cxx='$(basename "${CACHED_COMPILER:-unknown}")'); cleaning build directory..."
        rm -rf "$BUILD_DIR"
    fi
fi

echo "==============================================="
echo " Building wild_card_matcher_test"
echo " Host Arch:     $HOST_ARCH ($RAW_HOST_ARCH)"
echo " Target Arch:   $TARGET_ARCH"
if [ -n "$TARGET_TRIPLE" ]; then
    echo " Target Triple: $TARGET_TRIPLE"
fi
echo " Build Type:    $BUILD_TYPE"
echo " Compiler:      $RESOLVED_COMPILER"
echo "==============================================="

# Create the build directory
mkdir -p "$BUILD_DIR"

# 4. Configure the project with CMake
echo "-> Configuring CMake..."
cmake -S "$SCRIPT_DIR" -B "$BUILD_DIR" "${CMAKE_ARGS[@]}"

# 5. Compile the project
echo "-> Compiling with portable speed optimizations..."
# Automatically scales parallel compilation jobs (nproc on Linux, sysctl on macOS)
JOBS=$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)
cmake --build "$BUILD_DIR" -j "$JOBS"

echo "==============================================="
echo " Build successful!"
if [ "$HOST_OS" = "Linux" ] && [ "$IS_CROSS" = true ]; then
    echo " Target binary: ./build/bin/wild_card_matcher_test ($TARGET_ARCH)"
    echo " Run via QEMU:  $QEMU_BIN -L $QEMU_SYSROOT ./build/bin/wild_card_matcher_test"
else
    echo " Run via: ./build/bin/wild_card_matcher_test"
fi
echo "==============================================="