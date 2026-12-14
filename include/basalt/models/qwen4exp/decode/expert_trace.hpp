// Opt-in, bounded host-side trace for single-card Flash-Next cache research.
#pragma once

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace basalt::core {

class ExpertTrace {
public:
    ExpertTrace() = default;
    ExpertTrace(const ExpertTrace&) = delete;
    ExpertTrace& operator=(const ExpertTrace&) = delete;
    ~ExpertTrace() { finish("engine_exit"); }

    bool active() const { return file_ != nullptr; }

    // Exclusive creation: a new engine or a model reload must not overwrite a prior capture.
    bool open(const char* path) {
        if (file_ || !path || !*path) return false;
        limit_ = 1500;
        if (const char* v = std::getenv("BASALT_EXPERT_TRACE_WINDOWS")) {
            char* end = nullptr;
            const long x = std::strtol(v, &end, 10);
            if (end == v || *end || x < 1 || x > 20000) {
                std::fprintf(stderr, "expert trace: invalid window limit (expected 1..20000)\n");
                return false;
            }
            limit_ = x;
        }
        file_ = std::fopen(path, "wbx");
        if (!file_) {
            std::fprintf(stderr, "expert trace: could not exclusively create %s\n", path);
            return false;
        }
        io_.resize(1u << 20);
        (void) std::setvbuf(file_, io_.data(), _IOFBF, io_.size());
        epoch_ = Clock::now();
        std::fprintf(stderr, "expert trace: capturing up to %lld windows in %s\n",
                     (long long) limit_, path);
        return true;
    }

    static std::string num(double x) {
        if (!std::isfinite(x)) return "null";
        char b[64];
        std::snprintf(b, sizeof b, "%.9g", x);
        return b;
    }

    template<class T>
    static std::string array(const T* p, size_t n) {
        std::string s = "[";
        s.reserve(n * 5 + 2);
        for (size_t i = 0; i < n; ++i) {
            if (i) s += ',';
            s += std::to_string(p[i]);
        }
        s += ']';
        return s;
    }

    template<class T>
    static std::string array(const std::vector<T>& v) { return array(v.data(), v.size()); }

    static std::string float_array(const std::vector<float>& v) {
        std::string s = "[";
        for (size_t i = 0; i < v.size(); ++i) {
            if (i) s += ',';
            s += num(v[i]);
        }
        return s + ']';
    }

    static std::string counts(const std::vector<float>& v) {
        std::string s = "[";
        bool comma = false;
        for (size_t i = 0; i < v.size(); ++i) {
            if (v[i] == 0.0f) continue;
            if (comma) s += ',';
            comma = true;
            s += '[' + std::to_string(i) + ',' + num(v[i]) + ']';
        }
        s += ']';
        return s;
    }

    void start(int64_t layers, int64_t experts, int64_t top_k,
               const std::vector<uint64_t>& layer_bytes, const std::vector<uint64_t>& slot_bytes,
               const std::vector<int32_t>& rank, const std::vector<float>& usage,
               int every, int swaps, double decay, bool across, double promotion_margin = 1.5,
               const std::vector<float>& decay_by_layer = {},
               const std::vector<float>& promotion_margin_by_layer = {}, bool global_by_size = false, bool global_best_fit = false) {
        if (!active()) return;
        layers_ = layers;
        event("start", "\"schema\":1,\"layers\":" + std::to_string(layers) +
              ",\"experts_per_layer\":" + std::to_string(experts) + ",\"top_k\":" + std::to_string(top_k) +
              ",\"layer_bytes\":" + array(layer_bytes) + ",\"slot_bytes\":" + array(slot_bytes) +
              ",\"prior_rank\":" + array(rank) + ",\"usage\":" + counts(usage) +
              ",\"adapt_every\":" + std::to_string(every) + ",\"adapt_swaps\":" + std::to_string(swaps) +
              ",\"adapt_decay\":" + num(decay) + ",\"across_layers\":" + (across ? "true" : "false") +
              ",\"global_allocation_by_size\":" + (global_by_size && !global_best_fit ? "true" : "false") +
              ",\"global_allocation_best_fit\":" + (global_best_fit ? "true" : "false") +
              ",\"promotion_margin\":" + num(promotion_margin) +
              ",\"adapt_decay_by_layer\":" + float_array(decay_by_layer) +
              ",\"promotion_margin_by_layer\":" + float_array(promotion_margin_by_layer) +
              ",\"max_windows\":" + std::to_string(limit_));
        flush();
    }

    // Initial map is dense (pair index -> slot, negative = not resident). Later maps are deltas.
    // Sample at scheduling and execution boundaries; no device query or synchronization.
    void state(const char* reason, int64_t round, int stage, int64_t slots, int64_t bytes,
               const std::vector<int32_t>& res, const std::vector<uint8_t>& protected_experts) {
        if (!active()) return;
        const bool full = prev_res_.size() != res.size();
        const bool changed = full || slots != prev_slots_ || bytes != prev_bytes_ ||
                             stage != prev_stage_ || prev_res_ != res || prev_protected_ != protected_experts;
        if (!changed) return;
        std::string f = "\"reason\":\"" + std::string(reason) + "\",\"engine_round\":" + std::to_string(round) +
                        ",\"stage\":" + std::to_string(stage) + ",\"slots\":" + std::to_string(slots) +
                        ",\"cache_bytes\":" + std::to_string(bytes);
        if (full) f += ",\"residency\":" + array(res);
        else {
            f += ",\"delta\":[";
            bool comma = false;
            for (size_t i = 0; i < res.size(); ++i) {
                if (prev_res_[i] == res[i]) continue;
                if (comma) f += ',';
                comma = true;
                f += '[' + std::to_string(i) + ',' + std::to_string(res[i]) + ']';
            }
            f += ']';
        }
        f += ",\"protected\":[";
        bool comma = false;
        for (size_t i = 0; i < protected_experts.size(); ++i) {
            if (!protected_experts[i]) continue;
            if (comma) f += ',';
            comma = true;
            f += std::to_string(i);
        }
        f += ']';
        prev_res_ = res;
        prev_protected_ = protected_experts;
        prev_slots_ = slots;
        prev_bytes_ = bytes;
        prev_stage_ = stage;
        event("state", f);
    }

    void begin_window(int64_t round, int stage, int n, const int* slots, const int* rows,
                      const int64_t* pos) {
        if (!active()) return;
        if (window_open_) { finish("nested_window"); return; }
        if (window_ >= limit_) { finish("window_limit"); return; }
        ++window_;
        window_open_ = true;
        layers_seen_ = 0;
        rows_ = 0;
        for (int i = 0; i < n; ++i) rows_ += rows[i];
        window_t0_ = Clock::now();
        event("window_begin", "\"engine_round\":" + std::to_string(round) + ",\"stage\":" + std::to_string(stage) +
              ",\"slots\":" + array(slots, (size_t) n) + ",\"rows\":" + array(rows, (size_t) n) +
              ",\"positions\":" + array(pos, (size_t) n));
    }

    // Called after the CPU pool finishes a layer. The existing planner has already supplied the IDs and kinds.
    void demand(int64_t layer, int64_t rows, int64_t k, const int32_t* ids, const int32_t* kind,
                int cpu_jobs, int fetch_groups, double plan_ms, double act_ms, double jobs_ms, double pool_ms) {
        if (!active() || !window_open_) return;
        ++layers_seen_;
        const size_t n = (size_t) rows * (size_t) k;
        event("demand", "\"layer\":" + std::to_string(layer) + ",\"rows\":" + std::to_string(rows) +
              ",\"k\":" + std::to_string(k) + ",\"ids\":" + array(ids, n) + ",\"kind\":" + array(kind, n) +
              ",\"cpu_jobs\":" + std::to_string(cpu_jobs) + ",\"fetch_groups\":" + std::to_string(fetch_groups) +
              ",\"plan_ms\":" + num(plan_ms) + ",\"act_ms\":" + num(act_ms) +
              ",\"jobs_ms\":" + num(jobs_ms) + ",\"pool_ms\":" + num(pool_ms));
    }

    void end_window(bool ok) {
        if (!active() || !window_open_) return;
        window_open_ = false;
        const bool complete = ok && layers_seen_ == layers_;
        if (complete) ++complete_;
        event("window_end", "\"ok\":" + std::string(ok ? "true" : "false") +
              ",\"complete_routes\":" + (complete ? "true" : "false") +
              ",\"layers_seen\":" + std::to_string(layers_seen_) + ",\"rows\":" + std::to_string(rows_) +
              ",\"elapsed_ms\":" + num(std::chrono::duration<double, std::milli>(Clock::now() - window_t0_).count()));
        if (window_ % 16 == 0 || window_ == limit_ || !ok) flush();
    }

    void kept(const int* rows, int n) {
        if (!active() || window_ == 0 || window_open_) return;
        event("kept", "\"rows\":" + array(rows, (size_t) n));
        if (window_ >= limit_) finish("window_limit");
    }

    void prompt_chunk(int slot, int64_t pos, int64_t rows, int64_t total) {
        if (!active()) return;
        event("prompt_chunk", "\"slot\":" + std::to_string(slot) + ",\"position\":" + std::to_string(pos) +
              ",\"rows\":" + std::to_string(rows) + ",\"total_tokens\":" + std::to_string(total));
    }

    void prompt_seed(int slot, int64_t tokens, const std::vector<uint32_t>& hist,
                     const std::vector<float>& usage, bool applied) {
        if (!active()) return;
        std::string f = "\"slot\":" + std::to_string(slot) + ",\"tokens\":" + std::to_string(tokens) +
                        ",\"applied\":" + (applied ? "true" : "false") + ",\"hist\":[";
        bool comma = false;
        for (size_t i = 0; i < hist.size(); ++i) {
            if (!hist[i]) continue;
            if (comma) f += ',';
            comma = true;
            f += '[' + std::to_string(i) + ',' + std::to_string(hist[i]) + ']';
        }
        f += "],\"usage_after\":" + counts(usage);
        event("prompt_seed", f);
    }

    // All moves for a phase in one record; no tracing on the CUDA copy worker.
    struct Move {
        int64_t in, out, slot;
        uint64_t in_bytes, out_bytes;
        int ok;   // -1: not known yet, 0: failed, 1: usable/published
    };

    void moves(const char* phase, int64_t planned_round, int64_t engine_round,
               const std::vector<Move>& m) {
        if (!active()) return;
        std::string f = "\"phase\":\"" + std::string(phase) + "\",\"planned_round\":" + std::to_string(planned_round) +
                        ",\"engine_round\":" + std::to_string(engine_round) + ",\"moves\":[";
        bool comma = false;
        for (const auto& x : m) {
            if (comma) f += ',';
            comma = true;
            f += '[' + std::to_string(x.in) + ',' + std::to_string(x.out) + ',' + std::to_string(x.slot) +
                 ',' + std::to_string(x.in_bytes) + ',' + std::to_string(x.out_bytes) + ',' + std::to_string(x.ok) + ']';
        }
        f += ']';
        event("moves", f);
    }

    void round(int64_t round, size_t base, size_t cap, size_t planned, size_t no_place,
               bool saturated, double decay) {
        if (!active()) return;
        event("adapt_round", "\"engine_round\":" + std::to_string(round) + ",\"base\":" + std::to_string(base) +
              ",\"cap\":" + std::to_string(cap) + ",\"planned\":" + std::to_string(planned) +
              ",\"no_place\":" + std::to_string(no_place) + ",\"saturated_next\":" +
              (saturated ? "true" : "false") + ",\"decay\":" + num(decay));
    }

    void usage_checkpoint(int64_t round, const std::vector<float>& usage) {
        if (!active()) return;
        event("usage_checkpoint", "\"engine_round\":" + std::to_string(round) + ",\"usage\":" + counts(usage));
    }

    void finish(const char* reason) {
        if (!active()) return;
        const std::string f = "\"reason\":\"" + std::string(reason) + "\",\"windows\":" + std::to_string(window_) +
                              ",\"complete_windows\":" + std::to_string(complete_) +
                              ",\"open_window\":" + (window_open_ ? "true" : "false");
        const std::string s = line("end", f);
        const bool written = std::fwrite(s.data(), 1, s.size(), file_) == s.size();
        const bool flushed = std::fflush(file_) == 0;
        const bool closed = std::fclose(file_) == 0;
        file_ = nullptr;
        std::fprintf(stderr, "expert trace: %s, %lld complete windows%s\n", reason,
                     (long long) complete_, written && flushed && closed ? "" : " (I/O error; capture incomplete)");
    }

private:
    using Clock = std::chrono::steady_clock;
    static constexpr size_t byte_limit_ = 128u << 20;
    std::FILE* file_{};
    std::vector<char> io_;
    Clock::time_point epoch_{}, window_t0_{};
    uint64_t seq_{};
    size_t bytes_{};
    int64_t limit_{}, window_{}, complete_{}, layers_{}, layers_seen_{}, rows_{};
    bool window_open_{};
    std::vector<int32_t> prev_res_;
    std::vector<uint8_t> prev_protected_;
    int64_t prev_slots_{-1}, prev_bytes_{-1};
    int prev_stage_{-1};

    std::string line(const char* type, const std::string& fields) {
        const auto us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - epoch_).count();
        return "{\"event\":\"" + std::string(type) + "\",\"seq\":" + std::to_string(++seq_) +
               ",\"window\":" + std::to_string(window_) + ",\"us\":" + std::to_string(us) +
               "," + fields + "}\n";
    }

    void fail_io() {
        if (!active()) return;
        (void) std::fclose(file_);
        file_ = nullptr;
        std::fprintf(stderr, "expert trace: I/O error; capture incomplete, tracing disabled\n");
    }

    void flush() {
        if (active() && std::fflush(file_) != 0) fail_io();
    }

    void event(const char* type, const std::string& fields) {
        if (!active()) return;
        const std::string s = line(type, fields);
        if (bytes_ + s.size() + 1024 > byte_limit_) {
            --seq_;   // the discarded record was not emitted
            finish("byte_limit");
            return;
        }
        if (std::fwrite(s.data(), 1, s.size(), file_) != s.size()) { fail_io(); return; }
        bytes_ += s.size();
    }
};

}  // namespace basalt::core
