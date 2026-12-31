# Builds src/cpp_core, the C++ sampler that Python can import.
#   cmake -S . -B build
#   cmake --build build
cmake_minimum_required(VERSION 3.24)
project(portfolio_sampler LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)  # turn the optimiser on
endif()

# Eigen is header-only: download a fixed version and point the compiler at it.
include(FetchContent)
FetchContent_Declare(
  eigen
  URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
  URL_HASH SHA256=8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72
  SOURCE_SUBDIR cmake  # a folder with no CMakeLists.txt, so Eigen's own build is skipped
)
FetchContent_MakeAvailable(eigen)

# pybind11 comes from requirements.txt; ask it where its CMake files are.
find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(
  COMMAND ${Python_EXECUTABLE} -m pybind11 --cmakedir
  OUTPUT_VARIABLE pybind11_DIR
  OUTPUT_STRIP_TRAILING_WHITESPACE
  COMMAND_ERROR_IS_FATAL ANY
)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(cpp_core cpp/samplers.cpp cpp/bindings.cpp)
target_include_directories(cpp_core SYSTEM PRIVATE ${eigen_SOURCE_DIR})
target_compile_options(cpp_core PRIVATE -Wall -Wextra)
set_target_properties(cpp_core PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/src)
