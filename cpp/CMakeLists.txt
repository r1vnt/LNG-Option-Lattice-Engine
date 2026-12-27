include(FetchContent)

# ==============================================================================
# Core C++20 lattice static library
# ==============================================================================
set(LATTICE_SOURCES
    src/black_scholes.cpp
    src/dividends.cpp
    src/tree.cpp
    src/batch.cpp
    src/greeks.cpp
    src/adjoint.cpp
)

if(LATTICE_CUDA AND CMAKE_CUDA_COMPILER)
    list(APPEND LATTICE_SOURCES cuda/tree_kernel.cu)
else()
    list(APPEND LATTICE_SOURCES src/cuda_stub.cpp)
endif()

add_library(lattice STATIC ${LATTICE_SOURCES})
add_library(lattice::lattice ALIAS lattice)

target_include_directories(lattice
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/cuda
)

target_compile_features(lattice PUBLIC cxx_std_20)
set_target_properties(lattice PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(MSVC)
    target_compile_options(lattice PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4 /O2>)
else()
    target_compile_options(lattice PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>)
endif()

if(LATTICE_OPENMP AND OpenMP_CXX_FOUND)
    if(MINGW)
        target_compile_options(lattice PUBLIC $<$<COMPILE_LANGUAGE:CXX>:-fopenmp>)
        find_library(_LATTICE_GOMP_STATIC NAMES libgomp.a)
        find_library(_LATTICE_PTHREAD_STATIC NAMES libwinpthread.a)
        if(_LATTICE_GOMP_STATIC AND _LATTICE_PTHREAD_STATIC)
            target_link_libraries(lattice PUBLIC ${_LATTICE_GOMP_STATIC} ${_LATTICE_PTHREAD_STATIC})
        else()
            target_link_libraries(lattice PUBLIC OpenMP::OpenMP_CXX)
        endif()
    else()
        target_link_libraries(lattice PUBLIC OpenMP::OpenMP_CXX)
    endif()
endif()

if(LATTICE_CUDA AND CMAKE_CUDA_COMPILER)
    target_compile_definitions(lattice PUBLIC LATTICE_WITH_CUDA=1)
    set_target_properties(lattice PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
endif()

# ==============================================================================
# C++ Unit Tests (CTest; optionally fetches Catch2 when LATTICE_FETCH_DEPS=ON)
# ==============================================================================
if(LATTICE_TESTS)
    if(LATTICE_FETCH_DEPS)
        FetchContent_Declare(
            Catch2
            GIT_REPOSITORY https://github.com/catchorg/Catch2.git
            GIT_TAG v3.7.1
        )
        FetchContent_MakeAvailable(Catch2)
    endif()

    foreach(test_name
        test_black_scholes
        test_tree
        test_dividends
        test_batch
        test_adjoint
    )
        add_executable(${test_name} tests/${test_name}.cpp)
        target_link_libraries(${test_name} PRIVATE lattice::lattice)
        add_test(NAME ${test_name} COMMAND ${test_name})
    endforeach()
endif()

# ==============================================================================
# Benchmarks (Google Benchmark via find_package or FetchContent, else fallback)
# ==============================================================================
if(LATTICE_BENCHMARKS)
    add_executable(bench_tree bench/bench_tree.cpp)
    target_link_libraries(bench_tree PRIVATE lattice::lattice)
    find_package(benchmark QUIET)
    if(NOT benchmark_FOUND AND LATTICE_FETCH_DEPS)
        set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
        FetchContent_Declare(
            googlebenchmark
            GIT_REPOSITORY https://github.com/google/benchmark.git
            GIT_TAG v1.9.1
        )
        FetchContent_MakeAvailable(googlebenchmark)
        set(benchmark_FOUND TRUE)
    endif()
    if(benchmark_FOUND)
        target_compile_definitions(bench_tree PRIVATE LATTICE_HAS_GBENCH=1)
        target_link_libraries(bench_tree PRIVATE benchmark::benchmark)
    endif()
endif()

# ==============================================================================
# pybind11 Python extension module: pricer._lattice
# ==============================================================================
if(LATTICE_PYTHON_BINDINGS)
    find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
    if(NOT pybind11_DIR)
        execute_process(
            COMMAND "${Python_EXECUTABLE}" -c "import pybind11; print(pybind11.get_cmake_dir())"
            OUTPUT_VARIABLE _pybind11_cmake_dir
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
        )
        if(_pybind11_cmake_dir)
            list(APPEND CMAKE_PREFIX_PATH "${_pybind11_cmake_dir}")
        endif()
    endif()
    find_package(pybind11 CONFIG QUIET)
    if(NOT pybind11_FOUND)
        FetchContent_Declare(
            pybind11
            GIT_REPOSITORY https://github.com/pybind/pybind11.git
            GIT_TAG v2.13.6
        )
        FetchContent_MakeAvailable(pybind11)
    endif()

    pybind11_add_module(_lattice MODULE bindings/module.cpp)
    target_link_libraries(_lattice PRIVATE lattice::lattice)
    if(MINGW)
        if(CMAKE_SIZEOF_VOID_P EQUAL 8)
            target_compile_definitions(_lattice PRIVATE MS_WIN64)
        endif()
        target_link_options(_lattice PRIVATE
            -static-libgcc
            -static-libstdc++
            -Wl,-Bstatic
            -lgomp
            -lpthread
            -Wl,-Bdynamic
        )
    endif()

    if(DEFINED SKBUILD)
        install(TARGETS _lattice LIBRARY DESTINATION pricer)
    else()
        set_target_properties(_lattice PROPERTIES
            LIBRARY_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/python/pricer"
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/python/pricer"
        )
    endif()
endif()
