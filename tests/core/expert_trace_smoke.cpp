// Standalone CPU-only smoke: c++ -std=c++17 -Iinclude tests/core/expert_trace_smoke.cpp -o /tmp/expert-trace-smoke
// Run with a new path argument, then inspect it with tools/expert_trace_summary.py.
#include "basalt/models/qwen4exp/decode/expert_trace.hpp"

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    basalt::core::ExpertTrace t;
    if (!t.open(argv[1])) return 1;
    t.start(2, 4, 2, {100, 200}, {100, 200}, {0, 1, 2, 3, 4, 5, 6, 7}, {}, 1, 2, 0.85, false);
    t.state("start", 0, 0, 2, 300, {0, -1, -1, -1, 1, -1, -1, -1}, {});
    const int slot = 0, rows = 2;
    const int64_t pos = 3;
    const int32_t ids[] = {0, 1, 0, 2}, kind[] = {0, -1, 0, 1};
    t.begin_window(1, 0, 1, &slot, &rows, &pos);
    t.demand(0, 2, 2, ids, kind, 1, 1, 0.1, 0.2, 0.3, 0.4);
    t.demand(1, 2, 2, ids, kind, 1, 1, 0.1, 0.2, 0.3, 0.4);
    t.end_window(true);
    t.kept(&rows, 1);
    t.round(2, 2, 8, 1, 0, true, 0.85);
    t.moves("planned", 2, 2, {{1, 0, 0, 100, 100, -1}});
    t.moves("ready", 2, 4, {{1, 0, 0, 100, 100, 1}});
    t.state("before_window", 4, 0, 2, 300, {-1, 0, -1, -1, 1, -1, -1, -1}, {});
    t.finish("test");
    return 0;
}
