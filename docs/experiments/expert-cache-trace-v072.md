# Flash-Next expert cache trace — 0.7.2

Research-only branch based on the server's recorded upstream commit `c696074aa19b348df8efcdf2ce5da31f3a61293e`. See the [data request](https://github.com/andulv/rtx5060-qwen/blob/main/EXPERT-CACHE-DATA.md) and [existing bundle](https://github.com/andulv/rtx5060-qwen/tree/main/results/expert-cache-data-2026-12-12).

## Purpose and limits

Capture ordered target expert demands, actual CPU/VRAM/PCIe classifications, grouped row boundaries, host dispatch timing, cache residency/capacity changes, prompt usage seeds and adaptive swap phases. This permits offline research on a trace of the actual workload, not just a ranking or sampled hit rate.

The first version supports the current 48-layer × 512-expert, top-10 Flash-Next, one GPU, one slot, adaptive host-planned path. It is opt-in. It starts after warmup and before requests. The trace itself adds no CUDA synchronization and changes no placement or inference policy. It writes buffered JSON Lines on the serving thread, not on CUDA copy workers. It can still affect timings. Do not use instrumented throughput as a production performance benchmark.

It captures target verify/decode work including rows that are later rejected, not per-expert MTP-drafter work or ordered prefill routes. It records prefill histograms where the existing seed logic exposes them. In the current pack the MTP expert weights are already GPU-resident. The trace contains no prompts, token IDs, outputs, logits, tool arguments or weights.

## Build and collect

Use the normal separate Release build for `qwen4exp` and CUDA SM120. Do not overwrite the working installation. Verify compilation and use a single short normal request to check that the trace is valid and includes all 48 layers. If successful, capture a few normal local-agent turns. There is no benchmark matrix.

Set the following **environment variables on the actual engine process**, or on the launcher/router if it inherits them into the child. Use an absolute new file path in a directory accessible only to the service account:

```bash
umask 077
mkdir -p /srv/basalt/expert-traces
export BASALT_EXPERT_TRACE=/srv/basalt/expert-traces/flash-next-01.jsonl
export BASALT_EXPERT_TRACE_WINDOWS=1500
```

Run the separate test service with the current Flash-Next model/settings and no competing engine on the GPU. The environment switch is off when unset. Use an unused path for each engine start (exclusive create, no append or overwrite). The optional window count is 1–20000; default 1500. There is also a hard 128 MiB trace limit. The engine continues serving after the trace stops. Use a shorter limit (e.g. 16) for the first smoke capture. Look for `expert trace:` messages in the engine log. If the path is not supported or the file cannot be created, tracing stays off; check the message. Do not interrupt an active session merely to close a trace.

The branch also includes `tools/expert_trace_summary.py` and a small CPU-only writer smoke test. Run the summary on the completed file. A capture is useful only when demand records contain the expected layer and row coverage, and the footer/sequence are intact. Incomplete or byte-limited windows must be excluded. If the engine stops before the capture limit, graceful exit writes a footer. Do not copy a file that is still being written. Compress completed traces, keep the raw capture local and transfer it only through an agreed private channel. Include the actual binary commit, pack SHA and effective config/startup log from the server. Keep the existing production config available for rollback.

## Format (schema 1)

All events have increasing `seq`, relative host monotonic `us` and current capture `window` (0 before the first window). Times are observational; host timestamps of phase boundaries are not exact GPU DMA timestamps. Expert pair index = layer × experts_per_layer + expert ID. The initial state and deltas are host residency, not a speculative prediction. A negative slot means nonresident. Slot sizes can vary. State events are snapshots at round/window and prompt boundaries, not every internal allocation or loan operation.

| Event | Data |
| --- | --- |
| start | Geometry, per-layer expert blob bytes, per-slot sizes, effective initial prior ranks, sparse usage, adaptive cadence/swap/decay settings. |
| state | Full initial pair-index-to-slot map, then deltas [pair index, slot], capacity, stage, protected expert indices, engine round and sampling reason. |
| window_begin | Slot IDs, starting positions, row counts, engine round/stage. Slot IDs are not persistent request IDs. |
| demand | One layer's row-major IDs and execution kind for all routed rows. Kind -1 CPU, 0 main VRAM, 1 PCIe/direct GPU work, 2 peer (not expected in scope). Negative ID means dropped route, not a demanded expert. CPU jobs and fetch-group counters; host plan/activation/job/pool milliseconds. A fetch-group count can be unavailable/zero on a device-planned tail; use kinds and geometry instead. |
| window_end | Verify success, whether all expected layer callbacks were seen, row count and elapsed host time. |
| kept | Rows actually retained by the decode policy per segment (not emitted-token count). |
| prompt_chunk | Slot, position, number of rows and total tokens for a successful prompt chunk. |
| prompt_seed | Aggregate per-expert histogram as [pair index, count], token count, whether seed was applied, sparse usage immediately after seeding. |
| adapt_round | Engine round, base and effective saturated cap, planned count, unavailable RAM places and next saturation, decay. |
| moves | Grouped adaptive moves, phases planned/evicted/ready (or published_unsettled if an alternate code path publishes before completion). Each row = [incoming pair, outgoing pair, slot, incoming bytes, outgoing copy bytes or 0 if no copy needed, status (-1 unknown, 0 failed, 1 published/usable)]. Planned and evicted are not actual H2D submission timestamps; ready is observed usability at the host scheduling boundary, not exact DMA completion time. Do not sum bytes across phases. |
| usage_checkpoint | Sparse usage sampled before ranking every 128 adaptation rounds, for calibrating replay. |
| end | Stop reason, attempted/complete window counts, whether a window was open. Missing footer means incomplete capture (I/O error or abrupt exit). |

Use the actual per-window demands and state to calibrate a fixed-route simulator. Verify that recorded classifications and state agree; loan handling can produce CPU work even if a slot is nominally resident. Treat a state delta as authoritative at its observation boundary. The data are not a guarantee of exact counterfactual routing: placement can change numerical rounding and subsequent token choices. Do not infer throughput directly from hit rate.

## Quick server handoff

Return the first valid trace plus its summary and startup/config evidence. Record any missing layer callbacks, build problems or trace overhead. If the trace is useful, a second distinct normal session (different task or topic change) is valuable for held-out evaluation. No requirement to run multiple synthetic workloads.


## Adaptive policy experiment: promotion margin

The experimental branch accepts `BASALT_ADAPT_PROMOTION_MARGIN` on the engine process. This sets the minimum usage-score gain of an incoming expert over the resident expert it replaces. The default is 1.5. It does not change the minimum candidate usage (2.0), peer penalty, saturation or swap cap.

The setting is intentionally limited to the host-planned single-slot, single-GPU Flash-Next path with unequal expert blob sizes and per-layer ranking. A malformed setting or unsupported engine path fails at startup. If the variable is absent, the original policy is unchanged. The engine logs the effective override, and the trace start event adds `promotion_margin`.

To compare the simulator candidates, set `adapt-decay: 0.98` in the existing model configuration and restart the test engine for each value:

```sh
unset BASALT_ADAPT_PROMOTION_MARGIN  # original margin 1.5
export BASALT_ADAPT_PROMOTION_MARGIN=3.0
# Separate run:
export BASALT_ADAPT_PROMOTION_MARGIN=4.0
```

Set only one value per run. Keep the model, starting profile, context, MTP, CPU settings and workload constant. Disable route tracing for throughput comparisons. Record task completion time, decode rate, hit rate and adaptive copies. Trace-enabled comparisons are for policy measurements, not clean speed benchmarks.


## Adaptive policy experiment: decay by layer

Set `BASALT_ADAPT_DECAY_BY_LAYER` to a comma-separated list of zero-based `layer:factor` pairs. Valid factors are finite numbers from 0 to 1 inclusive. Layer IDs must be in 0..47, without duplicates. Unspecified layers retain the effective global `adapt-decay` value. If the variable is absent, the original scalar loop applies. The same engine restrictions as for the promotion margin apply.

```sh
# Example only; not a recommended layer selection.
export BASALT_ADAPT_DECAY_BY_LAYER=0:0.95,12:0.99,47:0.90
unset BASALT_ADAPT_DECAY_BY_LAYER  # restore scalar decay
```

The override changes only usage-count decay at the end of each adaptation round, not prompt seeding. The trace start event records the full effective `adapt_decay_by_layer` vector when enabled (empty means use the scalar `adapt_decay`). The round-level scalar is the fallback. A learned profile's heat depends on the decay factors; disable profile saving or use a separate output file for these runs. Use a common initial profile. Do not compare heterogeneous-decay heat directly across layers.


## Adaptive policy experiment: promotion margin by layer

Set `BASALT_ADAPT_PROMOTION_MARGIN_BY_LAYER` to zero-based `layer:margin` pairs, in the same format as decay overrides. Each value must be finite and in 0..1000000. An unspecified layer uses `BASALT_ADAPT_PROMOTION_MARGIN` if set, otherwise 1.5. The setting changes only the minimum gain in same-layer ranking. It does not alter physical slot allocation or the ranking of eligible swaps by raw gain. The same engine restrictions apply.

```sh
# Example only. Run the simulator on a held-out trace before choosing layers.
export BASALT_ADAPT_PROMOTION_MARGIN=3.0
export BASALT_ADAPT_PROMOTION_MARGIN_BY_LAYER=0:1.5,12:4.0,47:2.0
unset BASALT_ADAPT_PROMOTION_MARGIN_BY_LAYER
unset BASALT_ADAPT_PROMOTION_MARGIN
```

The trace start event records the effective `promotion_margin_by_layer` vector when enabled (empty means use the scalar `promotion_margin`). This and the decay vector are additive schema-1 fields. Older trace readers can still audit recorded residency; a counterfactual simulator must read these fields to replay heterogeneous settings correctly.

### Short validation sequence

1. Build the branch. Run the CPU-only `tier_rank_test` (existing legacy parity tests and new parameter tests). Confirm a short request with all three environment variables unset.
2. Compare global margin 1.5, 3.0 and 4.0 with global decay 0.98; keep the initial profile and workload the same. For throughput runs leave `BASALT_EXPERT_TRACE` unset.
3. Run one short trace with each per-layer override enabled separately. Verify the 48-value effective vector in the start event. Verify that all unset layers inherit the scalar.
4. Do not interpret arbitrary example layer selections as optimized policies. Select real candidates from separate offline traces; compare task time and quality, GPU/group hit rates and adaptive bytes. Record the exact commit and all effective settings.

## Adaptive policy experiment: global allocation within size classes

This is the first runtime approximation of the offline global byte-budget experiment. Enable it with
`BASALT_ADAPT_GLOBAL_ALLOCATION=1`. Unset the variable for the original policy. Use the existing single-GPU,
single-slot, host-planned Flash-Next configuration with a shared, profile-filled cache.

The physical slot sizes and RAM spare sizes remain fixed. Any layer may acquire a slot from a different layer
with exactly the same expert blob size. Each adaptation round pairs the hottest eligible nonresident experts
with the coldest unprotected residents in each size class, then ranks the pairs by heat gain per byte.
The original minimum candidate usage (2), global promotion margin, swap cap, saturation boost, prompt seeding,
RAM eviction and asynchronous refill phases remain in force. Equal heat does not trigger a swap.
Per-layer decay and margin overrides cannot be combined with this experiment.

The trace start record adds `global_allocation_by_size`. The existing move records include both expert layers
and bytes, so no new move schema is needed. This does not implement unrestricted allocation between different
blob sizes: that needs a different GPU slot allocator and RAM complement allocator. The simulated global
hit rates are not predictions for this restricted runtime policy.

### Test procedure

1. Build the separate branch and run the CPU-only `tier_rank_test` target.
2. Run a short request with the flag unset. Run it again with the flag set. Confirm normal responses, no
   incompatible slot errors and no RAM-spare errors.
3. Capture a short trace with the flag set. Confirm that some successful moves change layer, each preserves
   the blob size, the slot has sufficient capacity, no two resident experts own one slot, and the total bytes
   and per-size-class slot counts do not change except for ordinary loan/resize operations.
4. Compare the flag unset/set at the same `adapt-every`, `adapt-swaps`, margin and `adapt-decay` (start with
   0.98). Use cadence 8, 32 and 128 in separate runs only if useful; the runtime pipeline needs multiple
   windows to complete copies, and changing cadence also changes the effective heat half-life.
5. Disable tracing for throughput tests. Use ABBA ordering, identical model and starting profile, KV settings,
   prompt workloads and GPU power limit. Record wall time, decode window ms, row/group hits, H2D/D2H bytes,
   cross-layer moves, RAM spare misses and output-quality checks. Do not save over the initial expert profile.

No GPU build, parity or performance results are established by this patch.

## v0.7.3: global best-fit experiment

This branch ports the previous research settings to v0.7.3 without replacing its new per-expert
size checks or RAM spare allocator. Use the same uniform-within-layer Flash-Next pack as before.

- Unset `BASALT_ADAPT_GLOBAL_ALLOCATION`: original upstream layer policy.
- Set it to `1`: the previous equal-size class policy.
- Set it to `best-fit`: global one-for-one swaps, based on the physical capacity of each GPU slot.

The best-fit ranker chooses the largest positive heat gain per incoming byte among compatible
candidate/victim pairs. The slot's capacity stays fixed even when a smaller expert occupies it.
Equal scores prefer less wasted capacity. Protected experts, the promotion margin, the minimum
usage, the swap cap and the existing asynchronous refill phases still apply. The RAM allocator
uses upstream's best-fit reuse; a round with no compatible free RAM place defers the move.
No splitting, coalescing, relocation of retained experts or additional VRAM allocation occurs.
It can waste more bytes than the equal-size policy; measure both hit rate and unused capacity.
The trace has a separate `global_allocation_best_fit` field.

### Server comparison

Build the v0.7.3 upstream tag, the v0.7.3 port commit, and this best-fit commit separately.
Run `tier_rank_test` and the trace smoke test (the latter as a standalone C++20 program).
For every test keep the same model checksum, start profile, context, KV, pool, MTP, power limit
and workload. Disable trace for throughput. Start with decay 0.98 and promotion margin 4;
compare the equal-size and best-fit policies with the same cadence and swap cap. Repeat matched
runs in ABBA order. Keep the 0.7.2 build as the previous experimental reference.
Use a separate short trace to audit actual slot capacities, duplicate slots, cross-size moves,
physical vs occupied bytes and deferred RAM spares. Check greedy output/quality; placement may
change rounding. Do not overwrite the original profile. Verify prompt loans and KV shrink/regrow
with the best-fit policy enabled, not only steady decode.

Full GPU compilation, quality and throughput validation require the server.
