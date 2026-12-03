cmake_minimum_required(VERSION 3.24)

# the version of pyproject.toml
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/pyproject.toml" BATCH_PDHG_VERSION REGEX "^version = ")
string(REGEX REPLACE "^version = \"([^\"]+)\".*" "\\1" BATCH_PDHG_VERSION "${BATCH_PDHG_VERSION}")

# every major architecture of the toolkit; -DCMAKE_CUDA_ARCHITECTURES=native builds for the local GPU only
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
  set(CMAKE_CUDA_ARCHITECTURES all-major)
endif()

project(batch_pdhg VERSION ${BATCH_PDHG_VERSION} LANGUAGES C CXX CUDA)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(BATCH_PDHG_BUILD_TESTS "Build the C tests and the benchmark" ON)
option(BATCH_PDHG_BUILD_PYTHON "Install the shared library into the Python package" OFF)
set(BATCH_PDHG_PYTHON_PIP_CUDA "" CACHE STRING
    "CUDA major version of the NVIDIA pip wheels the Python library loads; empty for the CUDA toolkit")

find_package(CUDAToolkit REQUIRED)

# compiled once, linked into a static library (C programs) and a shared one (Python, ctypes)
add_library(batch_pdhg_objects OBJECT
  src/batch_pdhg.c
  src/infeasibility.cu
  src/preconditioner.cu
  src/solver.cu
  src/spmm_backend.cu
  src/termination.cu
  src/update.cu
  src/utils.cu)
target_include_directories(batch_pdhg_objects
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/internal)
target_link_libraries(batch_pdhg_objects PUBLIC CUDA::cudart CUDA::cusparse CUDA::cublas m)
set_target_properties(batch_pdhg_objects PROPERTIES POSITION_INDEPENDENT_CODE ON)
# all-major includes architectures that CUDA 12 deprecates
target_compile_options(batch_pdhg_objects PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo -Wno-deprecated-gpu-targets>)

add_library(batch_pdhg STATIC $<TARGET_OBJECTS:batch_pdhg_objects>)
target_include_directories(batch_pdhg PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(batch_pdhg PUBLIC CUDA::cudart CUDA::cusparse CUDA::cublas m)

add_library(batch_pdhg_shared SHARED $<TARGET_OBJECTS:batch_pdhg_objects>)
set_target_properties(batch_pdhg_shared PROPERTIES OUTPUT_NAME batch_pdhg)
target_link_libraries(batch_pdhg_shared PUBLIC CUDA::cudart CUDA::cusparse CUDA::cublas m)

if(BATCH_PDHG_BUILD_PYTHON)
  # the CUDA libraries of the NVIDIA pip wheels next to the package, or of the toolkit of the build
  if(BATCH_PDHG_PYTHON_PIP_CUDA STREQUAL "12")
    set(BATCH_PDHG_RPATH "")
    foreach(BATCH_PDHG_NVIDIA_LIB cuda_runtime cublas cusparse nvjitlink)
      list(APPEND BATCH_PDHG_RPATH "$ORIGIN/../nvidia/${BATCH_PDHG_NVIDIA_LIB}/lib")
    endforeach()
  elseif(BATCH_PDHG_PYTHON_PIP_CUDA STREQUAL "")
    set(BATCH_PDHG_RPATH "${CUDAToolkit_LIBRARY_DIR}")
  else()
    message(FATAL_ERROR "BATCH_PDHG_PYTHON_PIP_CUDA must be empty or 12, got '${BATCH_PDHG_PYTHON_PIP_CUDA}'.")
  endif()
  set_target_properties(batch_pdhg_shared PROPERTIES BUILD_WITH_INSTALL_RPATH TRUE INSTALL_RPATH "${BATCH_PDHG_RPATH}")
  install(TARGETS batch_pdhg_shared LIBRARY DESTINATION batch_pdhg COMPONENT python)
endif()

if(BATCH_PDHG_BUILD_TESTS)
  add_library(batch_pdhg_test_utils STATIC test/lp_generator.c test/cpu_reference.c)
  target_include_directories(batch_pdhg_test_utils PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/test)
  target_link_libraries(batch_pdhg_test_utils PUBLIC batch_pdhg)

  add_executable(test_batch_pdhg test/test_batch_pdhg.c)
  target_link_libraries(test_batch_pdhg PRIVATE batch_pdhg_test_utils)

  add_executable(bench_batch_pdhg test/bench_batch_pdhg.c)
  target_link_libraries(bench_batch_pdhg PRIVATE batch_pdhg_test_utils)

  enable_testing()
  add_test(NAME test_batch_pdhg COMMAND test_batch_pdhg)
endif()
