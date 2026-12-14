// Opt-in cache-policy experiments for the single-card, variable-size expert tier.
#pragma once

#include <cerrno>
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

}  // namespace basalt::models::qwen4exp::serve
