cmake_minimum_required(VERSION 3.24)

project(
    lng_lattice_engine
    VERSION 0.1.0
    DESCRIPTION "C++/CUDA/PyTorch binomial lattice engine for US LNG options"
    LANGUAGES CXX
)

# ------------------------------------------------------------------------------
# Build options
# ------------------------------------------------------------------------------
option(LATTICE_OPENMP "Enable OpenMP CPU multithreading" ON)
option(LATTICE_CUDA "Enable CUDA GPU binomial kernels" OFF)
option(LATTICE_TESTS "Build C++ unit tests" ON)
option(LATTICE_BENCHMARKS "Build C++ / CUDA benchmarks" OFF)
option(LATTICE_PYTHON_BINDINGS "Build pybind11 Python extension module" ON)
option(LATTICE_FETCH_DEPS "Use CMake FetchContent for Catch2/benchmark/pybind11 if missing" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose build type" FORCE)
endif()

# ------------------------------------------------------------------------------
# Optional OpenMP and CUDA toolchains
# ------------------------------------------------------------------------------
if(LATTICE_OPENMP)
    find_package(OpenMP QUIET)
    if(OpenMP_CXX_FOUND)
        message(STATUS "OpenMP enabled: ${OpenMP_CXX_FLAGS}")
    else()
        message(STATUS "OpenMP requested but not found; continuing single-threaded")
    endif()
endif()

if(LATTICE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
            set(CMAKE_CUDA_ARCHITECTURES native)
        endif()
        message(STATUS "CUDA enabled: ${CMAKE_CUDA_COMPILER} (arch=${CMAKE_CUDA_ARCHITECTURES})")
    else()
        message(STATUS "LATTICE_CUDA=ON but nvcc not found; building CPU-only targets")
        set(LATTICE_CUDA OFF)
    endif()
endif()

if(LATTICE_TESTS)
    enable_testing()
endif()

# ------------------------------------------------------------------------------
# Subdirectories
# ------------------------------------------------------------------------------
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cpp/CMakeLists.txt")
    add_subdirectory(cpp)
else()
    message(STATUS "cpp/CMakeLists.txt not present yet; skipping C++ targets")
endif()
