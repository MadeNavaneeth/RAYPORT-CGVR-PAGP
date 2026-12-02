cmake_minimum_required(VERSION 3.24)
project(rayport LANGUAGES CXX)

option(RAYPORT_ENABLE_CUDA "Build the CUDA renderer" ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(MSVC)
  add_compile_options(/W3)
endif()

# ---- CPU reference -----------------------------------------------------------
add_executable(raycast_cpu kernels/cpu/raycast_cpu.cpp)
target_include_directories(raycast_cpu PRIVATE kernels/common)
find_package(Threads REQUIRED)
target_link_libraries(raycast_cpu PRIVATE Threads::Threads)

# ---- CUDA backend ------------------------------------------------------------
if(RAYPORT_ENABLE_CUDA)
  # Default to the project's RTX 3070 Ti. Override this for other GPUs.
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 86)
  endif()
  enable_language(CUDA)
  if(NOT DEFINED CMAKE_CUDA_STANDARD)
    set(CMAKE_CUDA_STANDARD 17)
  endif()
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  add_executable(raycast_cuda kernels/cuda/raycast_cuda.cu)
  target_include_directories(raycast_cuda PRIVATE kernels/common)
  # Fast math changes the numerical comparison with the CPU reference.
  message(STATUS "rayport: CUDA architectures = ${CMAKE_CUDA_ARCHITECTURES}")
else()
  message(STATUS "rayport: CUDA disabled; building CPU reference only")
endif()
