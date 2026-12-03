# The engine: C++20 + CUDA for Jetson Thor (sm_110a) or GB10 (sm_121a).
# Each line of work owns one subdirectory with its own CMakeLists.txt; it is picked up when present.
cmake_minimum_required(VERSION 3.28)
if(NOT DEFINED CMAKE_CUDA_COMPILER)
  foreach(_nvcc /usr/local/cuda/bin/nvcc /usr/local/cuda-13.2/bin/nvcc /usr/local/cuda-13.0/bin/nvcc)
    if(EXISTS ${_nvcc})
      set(CMAKE_CUDA_COMPILER ${_nvcc})
      break()
    endif()
  endforeach()
endif()
# Block-scaled MMA / tcgen05 needs the arch-specific target: compute_110a/sm_110a (Thor) or compute_121a/sm_121a (GB10).
set(DSGB10_ARCH "110a" CACHE STRING "CUDA SM architecture (110a for Jetson Thor, 121a for DGX Spark GB10)")
set(DSGB10_TP "4" CACHE STRING "Tensor parallel degree (2 or 4)")
set(CMAKE_CUDA_ARCHITECTURES OFF)
project(dsgb10 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
if(DSGB10_ARCH MATCHES "^110")
  add_compile_definitions(DSGB10_SM110=1)
endif()
add_compile_definitions(DSGB10_TP=${DSGB10_TP})
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -gencode arch=compute_${DSGB10_ARCH},code=sm_${DSGB10_ARCH} --expt-relaxed-constexpr -lineinfo")
set(CMAKE_CXX_FLAGS_RELEASE "-O3")
set(CMAKE_CUDA_FLAGS_RELEASE "-O3")

include_directories(${CMAKE_CURRENT_SOURCE_DIR})

foreach(dir common weights comm kernels attn dspark engram model server tests)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${dir}/CMakeLists.txt)
    add_subdirectory(${dir})
  endif()
endforeach()

# This project's fleet file beside the binaries that read one (dsgb10_rank, ring_test, coll_tests), as
# fleet.conf, where they look by default; run4.sh and service.sh install their FLEET beside the copies
# they run, and --fleet FILE reads another.
if(DSGB10_TP EQUAL 2)
  set(_fleet_conf ${CMAKE_CURRENT_SOURCE_DIR}/../fleet/thor_tp2.conf)
else()
  set(_fleet_conf ${CMAKE_CURRENT_SOURCE_DIR}/../fleet/homelab.conf)
endif()
foreach(dir server comm model)
  configure_file(${_fleet_conf} ${CMAKE_BINARY_DIR}/${dir}/fleet.conf COPYONLY)
endforeach()
