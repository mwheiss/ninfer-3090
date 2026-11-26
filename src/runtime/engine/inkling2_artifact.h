#pragma once

#include <filesystem>

namespace ninfer::runtime {

// True when the artifact's text component is Inkling-2.
[[nodiscard]] bool artifact_is_inkling2(const std::filesystem::path& artifact) noexcept;

} // namespace ninfer::runtime
