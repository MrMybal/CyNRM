// Copyright (c) 2026 CyNRM Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/vk/headless_host.hpp"
#include "cynrm/vk/session_vk.hpp"

#include <doctest/doctest.h>

namespace cynrm::test {

// One Vulkan device for the whole test program.
inline cynnl::vk::HeadlessHost& sharedHost() {
    static auto hostRes = []() {
        cynnl::vk::HeadlessHostOptions opts{};
        opts.printDeviceSummary = true;
        return cynnl::vk::HeadlessHost::create(opts);
    }();
    REQUIRE(hostRes.ok());
    return *hostRes.value();
}

inline vk::VkNrmSession makeSession(const NrmAsset& asset, uint32_t maxWidth, uint32_t maxHeight,
                                    cynnl::ExecutionBackend backend = cynnl::ExecutionBackend::Auto,
                                    bool dynamicLighting = false) {
    auto& host = sharedHost();
    vk::VkNrmSessionCreateInfo ci{};
    ci.maxWidth = maxWidth;
    ci.maxHeight = maxHeight;
    ci.inferBackend = backend;
    ci.uploadQueue = host.queue();
    ci.uploadCmdPool = host.commandPool();
    ci.dynamicLighting = dynamicLighting;
    auto res = vk::VkNrmSession::create(host.ctx(), asset, ci);
    REQUIRE(res.ok());
    return std::move(res.value());
}

} // namespace cynrm::test
