cmake_minimum_required(VERSION 3.24)
project(rayport LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT DEFINED CMAKE_CUDA_STANDARD)
  set(CMAKE_CUDA_STANDARD 17)
endif()
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Target the local 3070 Ti (Ampere, sm_86). Keep 75 in the list so the same
# tree still builds on a Turing (T4) box without editing this file.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 86)
endif()

if(MSVC)
  add_compile_options(/W3)
endif()

# ---- CPU reference -----------------------------------------------------------
add_executable(raycast_cpu kernels/cpu/raycast_cpu.cpp)
target_include_directories(raycast_cpu PRIVATE kernels/common)
find_package(Threads REQUIRED)
target_link_libraries(raycast_cpu PRIVATE Threads::Threads)

# ---- CUDA backend ------------------------------------------------------------
add_executable(raycast_cuda kernels/cuda/raycast_cuda.cu)
target_include_directories(raycast_cuda PRIVATE kernels/common)
# NOTE: do not add --use_fast_math here. The paper claims bit-level agreement
# with the CPU reference, and fast-math breaks that claim.

message(STATUS "rayport: CUDA architectures = ${CMAKE_CUDA_ARCHITECTURES}")
