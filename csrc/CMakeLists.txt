cmake_minimum_required(VERSION 3.15)
project(nlcodec_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# ── Dependencies ──
include(FetchContent)
FetchContent_Declare(json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG v3.11.3)
FetchContent_MakeAvailable(json)
find_package(ZLIB REQUIRED)

# ── Core library ──
add_library(nlcodec_bpe STATIC nlcodec/nlcodec.cpp nlcodec/bpe.cpp)
target_include_directories(nlcodec_bpe PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(nlcodec_bpe PUBLIC nlohmann_json::nlohmann_json ZLIB::ZLIB)
target_compile_options(nlcodec_bpe PRIVATE -O3 -Wall -Wextra)

# ── pybind11 module (optional) ──
option(NLCODEC_BUILD_PYBIND "Build pybind11 Python module" ON)
if(NLCODEC_BUILD_PYBIND)
    find_package(pybind11 CONFIG QUIET)
    if(NOT pybind11_FOUND)
        FetchContent_Declare(pybind11
            GIT_REPOSITORY https://github.com/pybind/pybind11.git
            GIT_TAG v2.13.6)
        FetchContent_MakeAvailable(pybind11)
    endif()
    pybind11_add_module(_nlcodec_cpp pybind/bindings.cpp)
    target_link_libraries(_nlcodec_cpp PRIVATE nlcodec_bpe)
    install(TARGETS _nlcodec_cpp DESTINATION .)
endif()

# ── Tests ──
option(NLCODEC_BUILD_TESTS "Build tests" ON)
if(NLCODEC_BUILD_TESTS)
    enable_testing()
    FetchContent_Declare(googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG v1.15.2)
    FetchContent_MakeAvailable(googletest)

    add_executable(nlcodec_tests tests/tests.cpp)
    target_link_libraries(nlcodec_tests PRIVATE nlcodec_bpe GTest::gtest_main)
    include(GoogleTest)
    gtest_discover_tests(nlcodec_tests)
endif()
