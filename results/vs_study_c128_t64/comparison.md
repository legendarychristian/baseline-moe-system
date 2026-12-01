# Baseline vs study: profiled comparison

- Study CSV: `../moe-directed-indepedent-study/results/final_gpu6_nn_c128_t64_profiled_v1/profile_runs.csv`
- Baseline CSV: `results/vs_study_c128_t64/profile_runs.csv`
- Prompts compared: **200** (paired by prompt_id; identical token ids verified)
- Tokens per prompt: ['64']
- Baseline greedy agreement with the replayed study tokens: mean 98.62%


## Inference speed

| Metric | System | Mean | Median | P10 | P90 |
|---|---|---|---|---|---|
| Decode throughput (tok/s) | baseline LRU 8/layer (128 total) | 15.90 | 15.98 | 14.98 | 16.67 |
| Decode throughput (tok/s) | study nn c128 prefetch=off | 5.30 | 5.37 | 5.10 | 5.56 |
| Decode throughput (tok/s) | study nn c128 prefetch=on | 4.84 | 4.93 | 4.64 | 5.09 |
| End-to-end throughput (tok/s) | baseline LRU 8/layer (128 total) | 14.44 | 14.51 | 13.63 | 15.10 |
| End-to-end throughput (tok/s) | study nn c128 prefetch=off | 3.98 | 4.05 | 3.81 | 4.17 |
| End-to-end throughput (tok/s) | study nn c128 prefetch=on | 3.72 | 3.79 | 3.61 | 3.89 |
| Time to first token (ms) | baseline LRU 8/layer (128 total) | 470.5 | 467.3 | 449.9 | 494.5 |
| Time to first token (ms) | study nn c128 prefetch=off | 4217 | 4103 | 3822 | 4576 |
| Time to first token (ms) | study nn c128 prefetch=on | 4198 | 4106 | 3780 | 4514 |
| Time per output token (ms) | baseline LRU 8/layer (128 total) | 63.01 | 62.56 | 59.97 | 66.76 |
| Time per output token (ms) | study nn c128 prefetch=off | 190.3 | 186.1 | 179.9 | 195.9 |
| Time per output token (ms) | study nn c128 prefetch=on | 209.0 | 202.9 | 196.4 | 215.7 |
| Total generation time (s) | baseline LRU 8/layer (128 total) | 4.44 | 4.41 | 4.24 | 4.69 |
| Total generation time (s) | study nn c128 prefetch=off | 16.21 | 15.82 | 15.36 | 16.78 |
| Total generation time (s) | study nn c128 prefetch=on | 17.37 | 16.89 | 16.43 | 17.75 |

## Cache

| Metric | System | Mean | Median | P10 | P90 |
|---|---|---|---|---|---|
| Hit rate (per token-expert access) | baseline LRU 8/layer (128 total) | 0.415 | 0.413 | 0.386 | 0.448 |
| Hit rate (per token-expert access) | study nn c128 prefetch=off | 0.439 | 0.437 | 0.400 | 0.474 |
| Hit rate (per token-expert access) | study nn c128 prefetch=on | 0.446 | 0.446 | 0.405 | 0.482 |
| Expert loads (count) | baseline LRU 8/layer (128 total) | 6746 | 6753 | 6436 | 7036 |
| Expert loads (count) | study nn c128 prefetch=off | 4857 | 4838 | 4565 | 5197 |
| Expert loads (count) | study nn c128 prefetch=on | 4862 | 4842 | 4568 | 5197 |
| Evictions (count) | baseline LRU 8/layer (128 total) | 6618 | 6625 | 6308 | 6908 |
| Evictions (count) | study nn c128 prefetch=off | 4729 | 4710 | 4437 | 5069 |
| Evictions (count) | study nn c128 prefetch=on | 4734 | 4714 | 4440 | 5069 |

## I/O overhead

| Metric | System | Mean | Median | P10 | P90 |
|---|---|---|---|---|---|
| Expert weights moved CPU->GPU (GB) | baseline LRU 8/layer (128 total) | 84.88 | 84.97 | 80.98 | 88.54 |
| Expert weights moved CPU->GPU (GB) | study nn c128 prefetch=off | 61.12 | 60.87 | 57.44 | 65.40 |
| Expert weights moved CPU->GPU (GB) | study nn c128 prefetch=on | 61.18 | 60.92 | 57.48 | 65.40 |
| Expert bytes per generated token (MB) | baseline LRU 8/layer (128 total) | 1326 | 1328 | 1265 | 1383 |
| Expert bytes per generated token (MB) | study nn c128 prefetch=off | 954.9 | 951.1 | 897.4 | 1022 |
| Expert bytes per generated token (MB) | study nn c128 prefetch=on | 955.9 | 951.9 | 898.1 | 1022 |
| Expert copy time on GPU (ms) | baseline LRU 8/layer (128 total) | 3218 | 3222 | 3073 | 3355 |
| Expert copy time on GPU (ms) | study nn c128 prefetch=off | 2361 | 2355 | 2217 | 2538 |
| Expert copy time on GPU (ms) | study nn c128 prefetch=on | 2367 | 2353 | 2226 | 2536 |
| Exposed expert-load stall (ms) | baseline LRU 8/layer (128 total) | 3218 | 3222 | 3073 | 3355 |
| Exposed expert-load stall (ms) | study nn c128 prefetch=off | 2178 | 2170 | 2037 | 2328 |
| Exposed expert-load stall (ms) | study nn c128 prefetch=on | 2145 | 2136 | 2001 | 2300 |
| Pinned staging copies (ms) | baseline LRU 8/layer (128 total) | 0.000 | 0.000 | 0.000 | 0.000 |
| Pinned staging copies (ms) | study nn c128 prefetch=off | 2676 | 2563 | 2373 | 2857 |
| Pinned staging copies (ms) | study nn c128 prefetch=on | 2511 | 2371 | 2184 | 2689 |
| Activation transfer calls (ms) | baseline LRU 8/layer (128 total) | 0.000 | 0.000 | 0.000 | 0.000 |
| Activation transfer calls (ms) | study nn c128 prefetch=off | 93.64 | 88.89 | 83.53 | 97.31 |
| Activation transfer calls (ms) | study nn c128 prefetch=on | 98.13 | 92.36 | 86.57 | 103.9 |
| Total I/O overhead (ms) | baseline LRU 8/layer (128 total) | 3218 | 3222 | 3073 | 3355 |
| Total I/O overhead (ms) | study nn c128 prefetch=off | 4948 | 4838 | 4497 | 5297 |
| Total I/O overhead (ms) | study nn c128 prefetch=on | 4754 | 4634 | 4298 | 5040 |
| I/O overhead share of generation (%) | baseline LRU 8/layer (128 total) | 72.51 | 73.15 | 69.47 | 74.33 |
| I/O overhead share of generation (%) | study nn c128 prefetch=off | 30.53 | 30.47 | 28.72 | 32.44 |
| I/O overhead share of generation (%) | study nn c128 prefetch=on | 27.34 | 27.29 | 25.87 | 28.91 |

## Memory

| Metric | System | Mean | Median | P10 | P90 |
|---|---|---|---|---|---|
| GPU peak allocated (GiB) | baseline LRU 8/layer (128 total) | 2.41 | 2.41 | 2.41 | 2.41 |
| GPU peak allocated (GiB) | study nn c128 prefetch=off | 2.41 | 2.41 | 2.41 | 2.41 |
| GPU peak allocated (GiB) | study nn c128 prefetch=on | 2.41 | 2.41 | 2.41 | 2.41 |
| GPU peak reserved (GiB) | baseline LRU 8/layer (128 total) | 12.91 | 12.91 | 12.91 | 12.91 |
| GPU peak reserved (GiB) | study nn c128 prefetch=off | 15.93 | 15.93 | 15.93 | 15.93 |
| GPU peak reserved (GiB) | study nn c128 prefetch=on | 15.93 | 15.93 | 15.93 | 15.93 |
| CPU RSS peak, sampled (GiB) | baseline LRU 8/layer (128 total) | 13.63 | 13.63 | 13.63 | 13.63 |
| CPU RSS peak, sampled (GiB) | study nn c128 prefetch=off | 15.64 | 15.64 | 15.64 | 15.64 |
| CPU RSS peak, sampled (GiB) | study nn c128 prefetch=on | 15.64 | 15.64 | 15.64 | 15.64 |

## Head-to-head (paired per prompt)

Ratio = study / baseline of the per-prompt values (median over prompts). Study better = share of prompts where the study is better.

### study nn c128 prefetch=off  vs  baseline LRU 8/layer (128 total)

| Metric | Study median | Baseline median | Median ratio | Study better |
|---|---|---|---|---|
| Decode throughput (tok/s) | 5.37 | 15.98 | 0.34x | 0/200 |
| End-to-end throughput (tok/s) | 4.05 | 14.51 | 0.28x | 0/200 |
| Time to first token (ms) | 4103 | 467.3 | 8.80x | 0/200 |
| Time per output token (ms) | 186.1 | 62.56 | 2.98x | 0/200 |
| Total generation time (s) | 15.82 | 4.41 | 3.59x | 0/200 |
| Hit rate (per token-expert access) | 0.437 | 0.413 | 1.06x | 188/200 |
| Expert loads (count) | 4838 | 6753 | 0.72x | 200/200 |
| Evictions (count) | 4710 | 6625 | 0.71x | 200/200 |
| Expert weights moved CPU->GPU (GB) | 60.87 | 84.97 | 0.72x | 200/200 |
| Expert bytes per generated token (MB) | 951.1 | 1328 | 0.72x | 200/200 |
| Expert copy time on GPU (ms) | 2355 | 3222 | 0.73x | 200/200 |
| Exposed expert-load stall (ms) | 2170 | 3222 | 0.68x | 200/200 |
| Pinned staging copies (ms) | 2563 | 0.000 | n/a (baseline 0) | 0/200 |
| Activation transfer calls (ms) | 88.89 | 0.000 | n/a (baseline 0) | 0/200 |
| Total I/O overhead (ms) | 4838 | 3222 | 1.50x | 0/200 |
| I/O overhead share of generation (%) | 30.47 | 73.15 | 0.42x | 200/200 |
| GPU peak allocated (GiB) | 2.41 | 2.41 | 1.00x | 0/200 |
| GPU peak reserved (GiB) | 15.93 | 12.91 | 1.23x | 0/200 |
| CPU RSS peak, sampled (GiB) | 15.64 | 13.63 | 1.15x | 0/200 |

### study nn c128 prefetch=on  vs  baseline LRU 8/layer (128 total)

| Metric | Study median | Baseline median | Median ratio | Study better |
|---|---|---|---|---|
| Decode throughput (tok/s) | 4.93 | 15.98 | 0.31x | 0/200 |
| End-to-end throughput (tok/s) | 3.79 | 14.51 | 0.26x | 0/200 |
| Time to first token (ms) | 4106 | 467.3 | 8.75x | 0/200 |
| Time per output token (ms) | 202.9 | 62.56 | 3.25x | 0/200 |
| Total generation time (s) | 16.89 | 4.41 | 3.83x | 0/200 |
| Hit rate (per token-expert access) | 0.446 | 0.413 | 1.08x | 194/200 |
| Expert loads (count) | 4842 | 6753 | 0.72x | 200/200 |
| Evictions (count) | 4714 | 6625 | 0.72x | 200/200 |
| Expert weights moved CPU->GPU (GB) | 60.92 | 84.97 | 0.72x | 200/200 |
| Expert bytes per generated token (MB) | 951.9 | 1328 | 0.72x | 200/200 |
| Expert copy time on GPU (ms) | 2353 | 3222 | 0.73x | 200/200 |
| Exposed expert-load stall (ms) | 2136 | 3222 | 0.67x | 200/200 |
| Pinned staging copies (ms) | 2371 | 0.000 | n/a (baseline 0) | 0/200 |
| Activation transfer calls (ms) | 92.36 | 0.000 | n/a (baseline 0) | 0/200 |
| Total I/O overhead (ms) | 4634 | 3222 | 1.43x | 0/200 |
| I/O overhead share of generation (%) | 27.29 | 73.15 | 0.38x | 200/200 |
| GPU peak allocated (GiB) | 2.41 | 2.41 | 1.00x | 0/200 |
| GPU peak reserved (GiB) | 15.93 | 12.91 | 1.23x | 0/200 |
| CPU RSS peak, sampled (GiB) | 15.64 | 13.63 | 1.15x | 0/200 |

## Notes on comparability

- **Same model, prompts, tokens, GPU expert budget**: OLMoE-1B-7B-0924-Instruct; the study's 128-expert shared cache vs. 16 per-layer LRU caches of 8 slots (128 experts). GPU peak allocated is the fair memory comparison.
- **Hit rate** counts one access per (token, top-k expert) pair routed to a GPU cache. The study's gpu6 scheduler routes only ranks 0-5 to the cache (ranks 6-7 run on CPU), the baseline routes all 8. `hit_rate_per_lookup` and `decode_hit_rate` in the baseline CSV give per-forward and decode-only views.
- **Generation**: the study free-runs HF `generate`; the baseline replays the study's tokens with a manual prefill + decode loop (teacher forcing). Both synchronize CUDA and timestamp after every token.
- **I/O**: baseline copies run on the compute stream, so copy time = exposed stall. The study copies on a side stream; only `exposed_load_wait_ms` stalls compute. Activation-transfer call times are host-blocking and include waiting for queued GPU work, so they are an upper bound on pure transfer time.
- **GPU peak reserved** reflects the PyTorch caching allocator after loading the full model to GPU and then offloading experts. It depends on loading procedure more than on the cache design.
- **Not comparable / not available for the baseline**: prediction metrics (no predictor), prefetch metrics (no prefetching), `gpu_expert_ms` and `host_enqueue_ms` (not instrumented), CPU expert math (baseline runs every expert on GPU).
