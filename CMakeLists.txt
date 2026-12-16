cmake_minimum_required(VERSION 3.22)
project(framepipe VERSION 0.1.0 LANGUAGES CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_compile_options(-O3 -Wall -Wextra)

set(FRAMEPIPE_SOURCES
    src/cpu_kernels.cpp
)

if(APPLE)
    list(APPEND FRAMEPIPE_SOURCES src/metal_backend.mm)
endif()

add_library(framepipe SHARED ${FRAMEPIPE_SOURCES})
target_include_directories(framepipe PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

if(APPLE)
    target_link_libraries(framepipe PUBLIC "-framework Metal" "-framework Foundation")
endif()

add_executable(framepipe_bench src/benchmark_main.cpp)
target_link_libraries(framepipe_bench PRIVATE framepipe)

enable_testing()
add_executable(framepipe_tests tests/test_framepipe.cpp)
target_link_libraries(framepipe_tests PRIVATE framepipe)
add_test(NAME framepipe_cpp_tests COMMAND framepipe_tests)
