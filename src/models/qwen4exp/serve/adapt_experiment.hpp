// Opt-in cache-policy experiments for the single-card, variable-size expert tier.
#pragma once

#include <cerrno>
#include <charconv>
#include <span>
#include <string>
#include <string_view>
#include <vector>
#include <cmath>
#include <cstdlib>

namespace basalt::models::qwen4exp::serve {

inline constexpr float kAdaptPromotionMargin = 1.5f;

// Reject malformed, nonfinite and out-of-range input instead of silently using the default.
inline bool parse_adapt_scalar(const char* text, float low, float high, float& value) {
    if (!text || !*text) return false;
    char* end = nullptr;
    errno = 0;
    const float parsed = std::strtof(text, &end);
    if (end == text || *end || errno == ERANGE || !std::isfinite(parsed) ||
        parsed < low || parsed > high) return false;
    value = parsed;
    return true;
}

// Sparse zero-based layer:value pairs; unspecified layers inherit fallback.
// Leave the output unchanged on failure.
inline bool parse_adapt_layers(const char* text, size_t layers, float fallback, float low, float high,
                               std::vector<float>& values) {
    if (!text || !*text || layers == 0) return false;
    std::vector<float> parsed(layers, fallback);
    std::vector<bool> seen(layers, false);
    std::string_view rest(text);
    for (;;) {
        const size_t comma = rest.find(',');
        const auto pair = rest.substr(0, comma);
        const size_t colon = pair.find(':');
        if (colon == std::string_view::npos || colon == 0 || colon + 1 == pair.size()) return false;
        size_t layer = 0;
        const auto key = pair.substr(0, colon);
        const auto result = std::from_chars(key.data(), key.data() + key.size(), layer);
        if (result.ec != std::errc{} || result.ptr != key.data() + key.size() ||
            layer >= layers || seen[layer]) return false;
        const std::string value(pair.substr(colon + 1));
        if (!parse_adapt_scalar(value.c_str(), low, high, parsed[layer])) return false;
        seen[layer] = true;
        if (comma == std::string_view::npos) break;
        rest.remove_prefix(comma + 1);
    }
    values.swap(parsed);
    return true;
}

inline void decay_adapt_usage(std::span<float> usage, size_t experts, float fallback,
                              std::span<const float> by_layer = {}) {
    if (by_layer.empty()) {
        for (float& v : usage) v *= fallback;
        return;
    }
    // The caller validates the layer count at initialization. -1 means inherit this path's scalar.
    for (size_t l = 0; l < by_layer.size(); ++l) {
        const float factor = by_layer[l] < 0.0f ? fallback : by_layer[l];
        for (float& v : usage.subspan(l * experts, experts)) v *= factor;
    }
}

inline std::vector<float> effective_adapt_layers(std::span<const float> overrides, float fallback) {
    std::vector<float> result(overrides.begin(), overrides.end());
    for (float& v : result) if (v < 0.0f) v = fallback;
    return result;
}

}  // namespace basalt::models::qwen4exp::serve
