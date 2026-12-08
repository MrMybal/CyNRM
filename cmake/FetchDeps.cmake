# doctest (MIT License) - unit & parity tests only (header-only).
# Prefers an existing doctest::doctest target or CyNNL's bundled third_party/doctest (zero network),
# falling back to FetchContent if needed.

if(CYNRM_BUILD_TESTS AND NOT TARGET doctest::doctest)
    set(_cynrm_doctest_candidates "")
    if(DEFINED CYNNL_DIR_ABS)
        list(APPEND _cynrm_doctest_candidates "${CYNNL_DIR_ABS}/third_party/doctest")
    endif()
    list(APPEND _cynrm_doctest_candidates "${CMAKE_CURRENT_SOURCE_DIR}/../CyNNL/third_party/doctest")

    set(_cynrm_doctest_dir "")
    foreach(_cand IN LISTS _cynrm_doctest_candidates)
        if(EXISTS "${_cand}/doctest.h")
            set(_cynrm_doctest_dir "${_cand}")
            break()
        endif()
    endforeach()

    if(_cynrm_doctest_dir)
        add_library(cynrm_doctest INTERFACE)
        cmake_path(GET _cynrm_doctest_dir PARENT_PATH _cynrm_doctest_inc)
        target_include_directories(cynrm_doctest SYSTEM INTERFACE "${_cynrm_doctest_inc}")
        add_library(doctest::doctest ALIAS cynrm_doctest)
        message(STATUS "CyNRM: using local doctest at ${_cynrm_doctest_dir}")
    else()
        include(FetchContent)
        FetchContent_Declare(
            doctest
            GIT_REPOSITORY https://github.com/doctest/doctest.git
            GIT_TAG        v2.4.11
            GIT_SHALLOW    TRUE
        )
        set(DOCTEST_WITH_TESTS OFF CACHE BOOL "" FORCE)
        set(DOCTEST_WITH_MAIN_IN_STATIC_LIB OFF CACHE BOOL "" FORCE)
        FetchContent_MakeAvailable(doctest)
    endif()
endif()
