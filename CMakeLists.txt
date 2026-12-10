cmake_minimum_required(VERSION 3.15...3.31)
project(hume_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(pybind11 CONFIG REQUIRED)
pybind11_add_module(_core src/hume_core/bindings.cpp)
target_include_directories(_core PRIVATE src/hume_core)

# Floating-point contraction affects descriptor reproducibility; see docs/numerics.md.
if(MSVC)
  target_compile_options(_core PRIVATE /O2 /bigobj /fp:contract)
else()
  target_compile_options(_core PRIVATE -O3 -ffp-contract=on)
endif()

install(TARGETS _core DESTINATION molhume)
