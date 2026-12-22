cmake_minimum_required(VERSION 3.23)

project(CyNRM
    VERSION 0.1.0
    DESCRIPTION "Cy Neural Raymarching - Real-time accelerated neural volumetric & SDF raymarching built on CyNNL 0.4.0 (C++20 + Slang + Vulkan 1.3/1.4)"
    LANGUAGES C CXX
)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(CYNRM_ENABLE_VULKAN       "Build Vulkan 1.3/1.4 + Slang runtime (cynrm_vk)"           ON)
option(CYNRM_EMBED_SPIRV         "Embed compiled SPIR-V shaders into cynrm_vk"               ON)
option(CYNRM_BUILD_TESTS         "Build CPU and (optional) Vulkan test suites"               ON)
option(CYNRM_BUILD_BENCHMARKS    "Build Vulkan benchmarks (requires Vulkan)"                 ON)
option(CYNRM_BUILD_CLI           "Build cynrm-bake command-line tool"                        ON)
option(CYNRM_WARNINGS_AS_ERRORS  "Treat warnings as errors on CyNRM targets"                 OFF)

if(PROJECT_IS_TOP_LEVEL)
    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
endif()

# Include local CMake scripts by path so we never shadow CyNNL's CMAKE_MODULE_PATH.
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/ImportCyNNL.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/FetchDeps.cmake")

# ---------------------------------------------------------------------------
# Warning / optimization flags helper
# ---------------------------------------------------------------------------
function(cynrm_configure_target target_name)
    target_compile_features(${target_name} PUBLIC cxx_std_20)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /permissive- /Zc:__cplusplus)
        if(CMAKE_GENERATOR MATCHES "Visual Studio")
            target_compile_options(${target_name} PRIVATE /MP)
        endif()
        if(CYNRM_WARNINGS_AS_ERRORS)
            target_compile_options(${target_name} PRIVATE /WX)
        endif()
        target_compile_definitions(${target_name} PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic -Wno-missing-field-initializers)
        if(CYNRM_WARNINGS_AS_ERRORS)
            target_compile_options(${target_name} PRIVATE -Werror)
        endif()
    endif()
endfunction()

# ---------------------------------------------------------------------------
# Target: cynrm_core (100% C++20, zero Vulkan dependency)
# ---------------------------------------------------------------------------
add_library(cynrm_core STATIC
    src/core/config.cpp
    src/core/occupancy_grid.cpp
    src/core/format.cpp
    src/core/lighting.cpp
    src/core/procedural.cpp
    src/core/raymarch_cpu.cpp
)
add_library(cynrm::core ALIAS cynrm_core)

target_include_directories(cynrm_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
target_link_libraries(cynrm_core PUBLIC cynnl::core)
cynrm_configure_target(cynrm_core)

# ---------------------------------------------------------------------------
# Target: cynrm_vk (Vulkan 1.3/1.4 + Slang runtime, optional)
# ---------------------------------------------------------------------------
if(CYNRM_ENABLE_VULKAN AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/vk/CMakeLists.txt")
    add_subdirectory(src/vk)
endif()

# ---------------------------------------------------------------------------
# Target: cynrm_bake (CPU + optional GPU volumetric & SDF baker)
# ---------------------------------------------------------------------------
set(_cynrm_bake_sources
    src/bake/baker_cpu.cpp
    src/bake/training_samples.cpp
)
if(CYNRM_ENABLE_VULKAN AND TARGET cynrm::vk AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/bake/baker_gpu.cpp")
    list(APPEND _cynrm_bake_sources src/bake/baker_gpu.cpp)
endif()

add_library(cynrm_bake STATIC ${_cynrm_bake_sources})
add_library(cynrm::bake ALIAS cynrm_bake)

target_include_directories(cynrm_bake
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
target_link_libraries(cynrm_bake PUBLIC cynrm::core)
if(CYNRM_ENABLE_VULKAN AND TARGET cynrm::vk AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/bake/baker_gpu.cpp")
    target_link_libraries(cynrm_bake PUBLIC cynrm::vk)
    target_compile_definitions(cynrm_bake PUBLIC CYNRM_BAKE_HAS_VULKAN=1)
    if(TARGET cynnl::vk_headless)
        target_link_libraries(cynrm_bake PRIVATE cynnl::vk_headless)
        target_compile_definitions(cynrm_bake PRIVATE CYNRM_BAKE_HAS_VK_HEADLESS=1)
    endif()
else()
    target_compile_definitions(cynrm_bake PUBLIC CYNRM_BAKE_HAS_VULKAN=0)
endif()
cynrm_configure_target(cynrm_bake)

if(CYNRM_BUILD_CLI AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/bake/main_cli.cpp")
    add_executable(cynrm-bake src/bake/main_cli.cpp)
    target_link_libraries(cynrm-bake PRIVATE cynrm::bake)
    cynrm_configure_target(cynrm-bake)
endif()

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
set(CYNRM_HAS_VK_HEADLESS FALSE)
if(TARGET cynnl::vk_headless)
    set(CYNRM_HAS_VK_HEADLESS TRUE)
endif()

if(CYNRM_BUILD_TESTS)
    enable_testing()

    add_executable(cynrm-tests-cpu
        tests/cpu/main.cpp
        tests/cpu/test_format_and_grid.cpp
        tests/cpu/test_raymarch_and_bake_cpu.cpp
        tests/cpu/test_asset_validation.cpp
        tests/cpu/test_cpu_session.cpp
        tests/cpu/test_dynamic_light.cpp
        tests/cpu/test_occupancy_dda.cpp
        tests/cpu/test_surface_march.cpp
        tests/cpu/test_training_samples.cpp
        tests/cpu/test_volumetric_march.cpp
    )
    target_link_libraries(cynrm-tests-cpu PRIVATE cynrm::core cynrm::bake doctest::doctest)
    cynrm_configure_target(cynrm-tests-cpu)
    add_test(NAME cynrm-tests-cpu COMMAND cynrm-tests-cpu)

    if(CYNRM_ENABLE_VULKAN AND TARGET cynrm::vk AND CYNRM_HAS_VK_HEADLESS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/vulkan/CMakeLists.txt")
        add_subdirectory(tests/vulkan)
    endif()
endif()

# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------
if(CYNRM_BUILD_BENCHMARKS AND CYNRM_ENABLE_VULKAN AND TARGET cynrm::vk AND CYNRM_HAS_VK_HEADLESS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/CMakeLists.txt")
    add_subdirectory(bench)
endif()
