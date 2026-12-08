cmake_minimum_required(VERSION 3.20)
project(arkavo_system_one_mlx LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Locate the MLX C++ SDK (include/mlx + lib/libmlx.dylib + lib/mlx.metallib).
# Pass -DMLX_PREFIX=/path/to/mlx or let CMake discover Homebrew / local uv cache.
if(NOT DEFINED MLX_PREFIX OR MLX_PREFIX STREQUAL "")
  set(_mlx_candidates
    "$ENV{MLX_PREFIX}"
    "/opt/homebrew"
    "/usr/local"
  )
  file(GLOB _uv_mlx "$ENV{HOME}/.cache/uv/archive-v0/*/mlx")
  list(APPEND _mlx_candidates ${_uv_mlx})
  foreach(_cand IN LISTS _mlx_candidates)
    if(EXISTS "${_cand}/include/mlx/mlx.h" AND EXISTS "${_cand}/lib/libmlx.dylib")
      set(MLX_PREFIX "${_cand}" CACHE PATH "Path to MLX C++ prefix" FORCE)
      break()
    endif()
  endforeach()
endif()

if(NOT EXISTS "${MLX_PREFIX}/include/mlx/mlx.h")
  message(FATAL_ERROR "MLX C++ headers not found. Set -DMLX_PREFIX=/path/to/mlx")
endif()

find_library(MLX_LIBRARY NAMES mlx PATHS "${MLX_PREFIX}/lib" NO_DEFAULT_PATH REQUIRED)
message(STATUS "Using MLX prefix: ${MLX_PREFIX}")
message(STATUS "Using MLX library: ${MLX_LIBRARY}")

set(CMAKE_BUILD_RPATH "${MLX_PREFIX}/lib")
set(CMAKE_INSTALL_RPATH "${MLX_PREFIX}/lib")

add_library(system_one STATIC
  src/tokenizer.cpp
  src/encoder.cpp
  src/system_one.cpp
  src/trainer.cpp
  src/c_api.cpp
)

target_include_directories(system_one
  PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_include_directories(system_one SYSTEM PRIVATE "${MLX_PREFIX}/include")

target_link_libraries(system_one PUBLIC "${MLX_LIBRARY}")
target_compile_options(system_one PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter)

add_library(system_one_shared SHARED
  src/tokenizer.cpp
  src/encoder.cpp
  src/system_one.cpp
  src/trainer.cpp
  src/c_api.cpp
)

set_target_properties(system_one_shared PROPERTIES OUTPUT_NAME "system_one")
target_include_directories(system_one_shared
  PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_include_directories(system_one_shared SYSTEM PRIVATE "${MLX_PREFIX}/include")
target_link_libraries(system_one_shared PUBLIC "${MLX_LIBRARY}")
target_compile_options(system_one_shared PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter)

add_executable(s1_cli src/main.cpp)
target_include_directories(s1_cli PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_include_directories(s1_cli SYSTEM PRIVATE "${MLX_PREFIX}/include")
target_link_libraries(s1_cli PRIVATE system_one)
target_compile_options(s1_cli PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter)
