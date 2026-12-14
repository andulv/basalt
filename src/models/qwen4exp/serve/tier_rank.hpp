#pragma once

#include "adapt_experiment.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

namespace basalt::models::qwen4exp::serve {

inline constexpr float kPeerHeldWeight = 0.35f;   // what an expert a peer holds is worth to the main card, against one nothing holds
inline constexpr float kPromoteMargin = 10.0f;   // extra usage a peer expert needs before moving to the main tier

struct Swap { float gain; int32_t layer, in, out, lout; };

struct SwapRankInput {
    int64_t layers, experts;
    std::span<const float> usage;
    std::span<const int32_t> res, profile, peer;
    std::span<const uint8_t> protected_experts;

    bool on_peer(size_t i) const { return !peer.empty() && peer[i] >= 0; }
    bool reserved(size_t i) const { return !protected_experts.empty() && protected_experts[i]; }
};

// A copy of the tables a ranking read: the ranking holds for as long as they still match it bit for bit.
class SwapRankSnapshot {
public:
    void take(const SwapRankInput& input) {
        layers_ = input.layers;
        experts_ = input.experts;
        usage_.assign(input.usage.begin(), input.usage.end());
        res_.assign(input.res.begin(), input.res.end());
        profile_.assign(input.profile.begin(), input.profile.end());
        peer_.assign(input.peer.begin(), input.peer.end());
        protected_.assign(input.protected_experts.begin(), input.protected_experts.end());
    }

    bool matches(const SwapRankInput& input) const {
        return layers_ == input.layers && experts_ == input.experts && same(usage_, input.usage) &&
               same(res_, input.res) && same(profile_, input.profile) && same(peer_, input.peer) &&
               same(protected_, input.protected_experts);
    }

private:
    int64_t layers_ = -1, experts_ = -1;
    std::vector<float> usage_;
    std::vector<int32_t> res_, profile_, peer_;
    std::vector<uint8_t> protected_;

    template <class T>
    static bool same(const std::vector<T>& a, std::span<const T> b) {
        return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
    }
};

class SwapRanker {
public:
    // The cap covers the base share; saturation counts main pairs, not the once fill.
    bool across(const SwapRankInput& input, size_t base, size_t cap, size_t saturation, std::vector<Swap>& swaps) {
        constexpr float once_bar = 1.0f;
        constexpr size_t once_cap = 16;
        swaps.clear();
        swaps.reserve(std::min(std::max(base, cap), input.usage.size() / 2));
        cand_.clear();
        vict_.clear();
        once_.clear();
        cand_.reserve(input.usage.size());
        vict_.reserve(input.usage.size());
        once_.reserve(input.usage.size());
        for (int32_t l = 0; l < input.layers; ++l) {
            const size_t off = (size_t) l * input.experts;
            for (int32_t e = 0; e < input.experts; ++e) {
                const size_t i = off + e;
                if (input.reserved(i)) continue;
                const float u = input.usage[i];
                if (input.res[i] >= 0) vict_.push_back({u, input.profile[i], l, e});
                else if (u >= 1.5f)
                    cand_.push_back({input.on_peer(i) ? u - kPromoteMargin : u, input.profile[i], l, e});
                else if (u >= once_bar && !input.on_peer(i)) once_.push_back({u, input.profile[i], l, e});
            }
        }

        const size_t pairs = std::min({cand_.size(), vict_.size(), std::max(cap, saturation)});
        const size_t vict_needed = once_.empty() ? pairs : std::min(vict_.size(), std::max(pairs, base));
        sort_prefix(cand_, pairs, better);
        sort_prefix(vict_, vict_needed, worse);
        // Descending candidates and ascending victims already give nonincreasing gains, in pairing order on ties.
        size_t ranked = 0;
        for (; ranked < pairs; ++ranked) {
            const Entry& c = cand_[ranked];
            const Entry& v = vict_[ranked];
            if (c.usage < v.usage + 1.5f) break;
            if (ranked < cap) swaps.push_back({c.usage - v.usage, c.layer, c.expert, v.expert, v.layer});
        }
        if (swaps.size() < base) {
            // When the base share isn't filled, all the main pairs fit. The once pass takes only the colder
            // victims left just after them, in the same order as the main pass.
            const size_t first = swaps.size();
            const size_t room = std::min({base - first, once_cap, once_.size(), vict_needed - first});
            sort_prefix(once_, room, better);
            for (size_t j = 0; j < room; ++j) {
                const Entry& c = once_[j];
                const Entry& v = vict_[first + j];
                if (!(v.usage < 1.5f - once_bar) || c.usage < v.usage + once_bar) break;
                swaps.push_back({c.usage - v.usage, c.layer, c.expert, v.expert, v.layer});
            }
        }
        return ranked >= saturation;
    }

    bool by_layer(const SwapRankInput& input, float promote_load, size_t cap, size_t saturation,
                  std::vector<Swap>& swaps, float promotion_margin = kAdaptPromotionMargin,
                  std::span<const float> promotion_margin_by_layer = {}) {
        swaps.clear();
        swaps.reserve(input.usage.size() / 2);
        layer_cand_.reserve((size_t) input.experts);
        layer_vict_.reserve((size_t) input.experts);
        for (int32_t l = 0; l < input.layers; ++l) {
            layer_cand_.clear();
            layer_vict_.clear();
            const size_t off = (size_t) l * input.experts;
            const float min_gain = !promotion_margin_by_layer.empty() && promotion_margin_by_layer[(size_t) l] >= 0.0f
                                       ? promotion_margin_by_layer[(size_t) l] : promotion_margin;
            float margin = kPromoteMargin;
            if (promote_load > 0.0f && !input.peer.empty()) {
                float all = 0.0f, on = 0.0f;
                for (int32_t e = 0; e < input.experts; ++e) {
                    const size_t i = off + e;
                    all += input.usage[i];
                    if (input.res[i] < 0 && input.on_peer(i)) on += input.usage[i];
                }
                if (all > 0.0f && on * 10.0f > promote_load * all) margin = 0.0f;
            }
            for (int32_t e = 0; e < input.experts; ++e) {
                const size_t i = off + e;
                if (input.reserved(i)) continue;
                const float u = input.usage[i];
                if (input.res[i] >= 0) layer_vict_.emplace_back(u, e);
                else if (u >= 2.0f) layer_cand_.emplace_back(input.on_peer(i) ? u - margin : u, e);
            }
            if (layer_cand_.empty() || layer_vict_.empty()) continue;
            // Keep the full sort ranges and comparators: ties in the per-layer path use their sort order.
            std::sort(layer_cand_.begin(), layer_cand_.end(), [](auto& a, auto& b) { return a.first > b.first; });
            const size_t pairs = std::min(layer_cand_.size(), layer_vict_.size());
            std::partial_sort(layer_vict_.begin(), layer_vict_.begin() + (std::ptrdiff_t) pairs, layer_vict_.end(),
                              [](auto& a, auto& b) { return a.first < b.first; });
            for (size_t i = 0; i < pairs; ++i) {
                const auto& c = layer_cand_[i];
                const auto& v = layer_vict_[i];
                if (c.first < v.first + min_gain) break;
                swaps.push_back({c.first - v.first, l, c.second, v.second, l});
            }
        }
        std::sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
        const bool saturated = swaps.size() >= saturation;
        if (swaps.size() > cap) swaps.resize(cap);
        return saturated;
    }

    // A fixed-size GPU slot and its RAM counterpart can trade only equal-size blobs.
    // Select the best causal heat gains across layers within each size class, then
    // spend the shared swap cap on the largest gains per byte.
    bool by_size(const SwapRankInput& input, std::span<const uint64_t> layer_bytes,
                 size_t cap, size_t saturation, std::vector<Swap>& swaps,
                 float promotion_margin = kAdaptPromotionMargin) {
        swaps.clear();
        if (layer_bytes.size() != (size_t) input.layers || !input.peer.empty()) return false;
        sizes_.assign(layer_bytes.begin(), layer_bytes.end());
        std::sort(sizes_.begin(), sizes_.end());
        sizes_.erase(std::unique(sizes_.begin(), sizes_.end()), sizes_.end());
        if (sizes_.empty() || sizes_.front() == 0) return false;
        const size_t limit = std::max(cap, saturation);
        size_t eligible = 0;
        for (uint64_t bytes : sizes_) {
            cand_.clear();
            vict_.clear();
            for (int32_t l = 0; l < input.layers; ++l) {
                if (layer_bytes[(size_t) l] != bytes) continue;
                const size_t off = (size_t) l * input.experts;
                for (int32_t e = 0; e < input.experts; ++e) {
                    const size_t i = off + e;
                    if (input.reserved(i)) continue;
                    const float u = input.usage[i];
                    // With equal heat keep residents, then prefer the lower pair ID.
                    if (input.res[i] >= 0) vict_.push_back({u, 0, l, e});
                    else if (u >= 2.0f) cand_.push_back({u, 0, l, e});
                }
            }
            const size_t pairs = std::min({cand_.size(), vict_.size(), limit});
            sort_prefix(cand_, pairs, better);
            sort_prefix(vict_, pairs, worse);
            for (size_t i = 0; i < pairs; ++i) {
                const Entry& c = cand_[i];
                const Entry& v = vict_[i];
                if (c.usage <= v.usage || c.usage < v.usage + promotion_margin) break;
                ++eligible;
                swaps.push_back({c.usage - v.usage, c.layer, c.expert, v.expert, v.layer});
            }
        }
        std::sort(swaps.begin(), swaps.end(), [&](const Swap& a, const Swap& b) {
            const double ga = (double) a.gain / layer_bytes[(size_t) a.layer];
            const double gb = (double) b.gain / layer_bytes[(size_t) b.layer];
            if (ga != gb) return ga > gb;
            return std::tie(a.layer, a.in, a.lout, a.out) < std::tie(b.layer, b.in, b.lout, b.out);
        });
        if (swaps.size() > cap) swaps.resize(cap);
        return eligible >= saturation;
    }

    // Global one-for-one swaps constrained by actual GPU slot capacity.
    // One sorted candidate queue per blob size and one victim queue per physical
    // capacity suffice: at each step only their heads can maximize heat gain/byte.
    bool by_fit(const SwapRankInput& input, std::span<const uint64_t> layer_bytes,
                std::span<const uint64_t> slot_capacity, size_t cap, size_t saturation,
                std::vector<Swap>& swaps, float promotion_margin = kAdaptPromotionMargin) {
        swaps.clear();
        if (layer_bytes.size() != (size_t) input.layers || !input.peer.empty()) return false;
        const size_t limit = std::max(cap, saturation);
        struct Bucket {
            uint64_t bytes;
            std::vector<Entry> entries;
            size_t next = 0;
        };
        std::vector<Bucket> candidates, victims;
        auto add = [](std::vector<Bucket>& buckets, uint64_t bytes, Entry entry) {
            auto it = std::find_if(buckets.begin(), buckets.end(),
                                   [bytes](const Bucket& b) { return b.bytes == bytes; });
            if (it == buckets.end()) {
                buckets.push_back({bytes, {}});
                it = buckets.end() - 1;
            }
            it->entries.push_back(entry);
        };
        for (int32_t l = 0; l < input.layers; ++l) {
            const uint64_t bytes = layer_bytes[(size_t) l];
            if (bytes == 0) { swaps.clear(); return false; }
            for (int32_t e = 0; e < input.experts; ++e) {
                const size_t i = (size_t) l * input.experts + e;
                if (input.reserved(i)) continue;
                const float heat = input.usage[i];
                const int32_t slot = input.res[i];
                if (slot >= 0) {
                    if ((size_t) slot >= slot_capacity.size() || slot_capacity[(size_t) slot] < bytes)
                        return false;
                    add(victims, slot_capacity[(size_t) slot], {heat, 0, l, e});
                } else if (heat >= 2.0f) {
                    add(candidates, bytes, {heat, 0, l, e});
                }
            }
        }
        for (auto& b : candidates)
            sort_prefix(b.entries, std::min(limit, b.entries.size()), better);
        for (auto& b : victims)
            sort_prefix(b.entries, std::min(limit, b.entries.size()), worse);
        size_t eligible = 0;
        for (; eligible < limit; ++eligible) {
            Bucket* cin = nullptr;
            Bucket* vout = nullptr;
            double best_gain = -1.0;
            for (auto& cb : candidates) {
                if (cb.next >= cb.entries.size()) continue;
                const Entry& c = cb.entries[cb.next];
                for (auto& vb : victims) {
                    if (vb.bytes < cb.bytes || vb.next >= vb.entries.size()) continue;
                    const Entry& v = vb.entries[vb.next];
                    const float gain = c.usage - v.usage;
                    if (gain <= 0.0f || c.usage < v.usage + promotion_margin) continue;
                    const double score = (double) gain / cb.bytes;
                    // Equal scores prefer less internal fragmentation, then pair IDs.
                    if (!cin || score > best_gain ||
                        (score == best_gain &&
                         std::make_tuple(vb.bytes - cb.bytes, c.layer, c.expert, v.layer, -v.expert) <
                         std::make_tuple(vout->bytes - cin->bytes, cin->entries[cin->next].layer,
                                         cin->entries[cin->next].expert, vout->entries[vout->next].layer,
                                         -vout->entries[vout->next].expert))) {
                        cin = &cb;
                        vout = &vb;
                        best_gain = score;
                    }
                }
            }
            if (!cin) break;
            const Entry& c = cin->entries[cin->next++];
            const Entry& v = vout->entries[vout->next++];
            if (eligible < cap)
                swaps.push_back({c.usage - v.usage, c.layer, c.expert, v.expert, v.layer});
        }
        return eligible >= saturation;
    }

private:
    std::vector<uint64_t> sizes_;
    struct Entry { float usage; int32_t rank, layer, expert; };
    std::vector<Entry> cand_, vict_, once_;
    std::vector<std::pair<float, int32_t>> layer_cand_, layer_vict_;

    static auto key(const Entry& e) { return std::tie(e.rank, e.layer, e.expert); }
    static bool better(const Entry& a, const Entry& b) {
        return a.usage != b.usage ? a.usage > b.usage : key(a) < key(b);
    }
    static bool worse(const Entry& a, const Entry& b) {
        return a.usage != b.usage ? a.usage < b.usage : key(a) > key(b);
    }
    template <class Compare>
    static void sort_prefix(std::vector<Entry>& entries, size_t n, Compare compare) {
        if (n == 0) return;
        const auto mid = entries.begin() + (std::ptrdiff_t) n;
        if (mid != entries.end()) std::nth_element(entries.begin(), mid, entries.end(), compare);
        std::sort(entries.begin(), mid, compare);
    }
};

}  // namespace basalt::models::qwen4exp::serve
