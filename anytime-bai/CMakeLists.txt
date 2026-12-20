cmake_minimum_required(VERSION 3.16)
project(anytime_bai LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
add_executable(bai src/main.cpp)
add_executable(policy_tests tests/policy_tests.cpp)
target_include_directories(policy_tests PRIVATE src)
if(MSVC)
    target_compile_options(bai PRIVATE /W4)
    target_compile_options(policy_tests PRIVATE /W4)
else()
    target_compile_options(bai PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_options(policy_tests PRIVATE -Wall -Wextra -Wpedantic)
endif()
enable_testing()
add_test(NAME policy_tests COMMAND policy_tests)

find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    add_test(NAME adaptive_reference
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_reference.py
                $<TARGET_FILE:policy_tests>)
    add_test(NAME nyccc_loader
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_loader.py)
endif()

if(Python3_Interpreter_FOUND)
    add_test(NAME prefix_invariance
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_prefix.py
                $<TARGET_FILE:bai>)
endif()
