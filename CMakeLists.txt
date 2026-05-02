cmake_minimum_required(VERSION 3.20)
project(parellele_ll_bt CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_compile_options(-Wall -Wextra -Wpedantic -O3 -march=native)

find_package(Threads REQUIRED)

include_directories(include)

add_executable(bench_bst bench/bench_bst.cpp)
target_link_libraries(bench_bst PRIVATE Threads::Threads)

add_executable(bench_list bench/bench_list.cpp)
target_link_libraries(bench_list PRIVATE Threads::Threads)
