add_executable(cynrm-tests-vulkan
    main.cpp
    test_vulkan_nrm.cpp
    test_vulkan_session.cpp
)
target_link_libraries(cynrm-tests-vulkan PRIVATE
    cynrm::vk
    cynrm::bake
    cynnl::vk_headless
    doctest::doctest
)
target_compile_definitions(cynrm-tests-vulkan PRIVATE
    CYNRM_TEST_SPIRV_DIR="${CYNRM_SPIRV_OUTPUT_DIR}"
)
cynrm_configure_target(cynrm-tests-vulkan)
add_test(NAME cynrm-tests-vulkan COMMAND cynrm-tests-vulkan)
