
cmake_minimum_required(VERSION 3.18)

project(RFSignalAnalyzerCore LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(
    _rf_core
    src/rf_core.cpp
    src/bindings.cpp
)

target_include_directories(
    _rf_core
    PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

set_target_properties(
    _rf_core
    PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY
    "${CMAKE_CURRENT_SOURCE_DIR}/../src/rf_analyzer/dsp"

    RUNTIME_OUTPUT_DIRECTORY
    "${CMAKE_CURRENT_SOURCE_DIR}/../src/rf_analyzer/dsp"
)

foreach(CONFIG RELEASE DEBUG RELWITHDEBINFO MINSIZEREL)
    set_target_properties(
        _rf_core
        PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY_${CONFIG}
        "${CMAKE_CURRENT_SOURCE_DIR}/../src/rf_analyzer/dsp"

        RUNTIME_OUTPUT_DIRECTORY_${CONFIG}
        "${CMAKE_CURRENT_SOURCE_DIR}/../src/rf_analyzer/dsp"
    )
endforeach()
