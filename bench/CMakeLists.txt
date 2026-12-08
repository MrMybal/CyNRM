add_executable(cynrm-bench
    main_bench.cpp
)
target_link_libraries(cynrm-bench PRIVATE
    cynrm::vk
    cynrm::bake
    cynnl::vk_headless
)
cynrm_configure_target(cynrm-bench)
