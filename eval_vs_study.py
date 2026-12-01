"""Run the baseline on the exact workload of a moe-directed-indepedent-study
profiled run, and write its results in that run's profile_runs.csv schema.

What is matched to the study run (experiments/benchmark_profiled.py):
  - model:        allenai/OLMoE-1B-7B-0924-Instruct, bf16 (config.py)
  - prompts:      every prompt_id in the study CSV, text from the same manifest,
                  tokenized with the same plain tokenizer(prompt) call
  - tokens:       the study's own generated token ids are replayed (teacher
                  forcing), so both systems process identical text and identical
                  expert routing work. Agreement with them is recorded as a check.
  - GPU budget:   the study's shared cache holds `cache_size` experts in total;
                  by default the baseline gets the same total, split evenly
                  across its 16 per-layer LRU caches (128 -> 8 slots/layer)
  - cold start:   cache emptied before every prompt (study: cache.reset())
  - warmup:       one unrecorded generation per configuration
  - timing:       CUDA-synchronized wall-clock timestamp after every token
                  (study: TokenTimer); TTFT, TPOT, decode tok/s derived identically
  - memory:       PyTorch allocator peaks reset per generation; process RSS
                  sampled every 10 ms (study: profiling.GenerationMemory)

Usage (from baseline-moe-system/, with the study's venv):
  python eval_vs_study.py \
      --study-csv ../moe-directed-indepedent-study/results/final_gpu6_nn_c128_t64_profiled_v1/profile_runs.csv \
      --manifest  ../moe-directed-indepedent-study/data/prompts/robust_eval_200_v1.jsonl \
      --output-dir results/vs_study_c128_t64

Re-running the same command resumes; completed (prompt, config) rows are kept.
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import threading
import time
from pathlib import Path

import torch
import transformers

from config import MODEL_ID, load_model, load_tokenizer
from measure import TransferTimer
from offload import OffloadedExperts

NUM_LAYERS = 16

# Columns this script adds after the study's own columns.
EXTRA_COLUMNS = [
    "system", "policy", "slots_per_layer", "total_slots", "prompt_tokens",
    "hit_rate_per_lookup", "decode_hits", "decode_misses", "decode_hit_rate",
    "prefill_h2d_bytes", "decode_h2d_bytes", "prefill_transfer_ms", "decode_transfer_ms",
    "agreement",
]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rss_bytes():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")


class GenerationMemory:
    """Same measurement as the study's profiling.GenerationMemory."""

    def __enter__(self):
        self.stop = threading.Event()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self.rss_start = self.rss_peak = rss_bytes()
        self.gpu_start = torch.cuda.memory_allocated()
        self.worker = threading.Thread(target=self._sample, daemon=True)
        self.worker.start()
        return self

    def _sample(self):
        while not self.stop.wait(0.01):
            self.rss_peak = max(self.rss_peak, rss_bytes())

    def __exit__(self, *exc):
        self.stop.set()
        self.worker.join()
        self.metrics = {
            "cpu_rss_start_bytes": self.rss_start,
            "cpu_rss_peak_sampled_bytes": max(self.rss_peak, rss_bytes()),
            "cpu_rss_sample_interval_ms": 10,
            "gpu_allocated_start_bytes": self.gpu_start,
            "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }
        return False


def load_workload(study_csv, manifest):
    """One entry per study prompt: (prompt_id, prompt text, study token ids)."""
    prompts = {}
    for line in Path(manifest).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            prompts[r["id"]] = r["prompt"]
    with open(study_csv, newline="") as f:
        reader = csv.DictReader(f)
        columns = list(reader.fieldnames)
        rows = list(reader)
    workload, tokens_of = [], {}
    for r in rows:
        ids = json.loads(r["new_token_ids"])
        if r["prompt_id"] in tokens_of:
            if tokens_of[r["prompt_id"]] != ids:
                raise RuntimeError(f"Study rows disagree on tokens for {r['prompt_id']}")
            continue
        if r["prompt_id"] not in prompts:
            raise RuntimeError(f"{r['prompt_id']} is not in {manifest}")
        tokens_of[r["prompt_id"]] = ids
        workload.append((r["prompt_id"], prompts[r["prompt_id"]], ids))
    return workload, columns, rows


def counters(experts):
    return {
        "lookups_hit": sum(x.hits for x in experts),
        "misses": sum(x.misses for x in experts),
        "bytes": sum(x.bytes_moved for x in experts),
        "accesses": sum(x.accesses for x in experts),
    }


@torch.inference_mode()
def run_prompt(model, tok, experts, timer, prompt, ref_ids):
    """Cold-cache teacher-forced generation of len(ref_ids) tokens, fully instrumented."""
    for x in experts:
        x.reset_cache()
    timer.collect_ms()  # drop anything left over
    inputs = tok(prompt, return_tensors="pt").to("cuda")
    ref = torch.tensor([ref_ids], device="cuda")
    n = ref.shape[1]

    with GenerationMemory() as memory:
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = model(**inputs, use_cache=True)                         # prefill -> token 1
        past = out.past_key_values
        preds = [out.logits[:, -1].argmax(-1)]
        torch.cuda.synchronize()
        stamps = [time.perf_counter()]
        c_mid, n_prefill_events = counters(experts), len(timer.pairs)
        for i in range(n - 1):                                        # decode -> tokens 2..n
            out = model(input_ids=ref[:, i:i + 1], past_key_values=past, use_cache=True)
            past = out.past_key_values
            preds.append(out.logits[:, -1].argmax(-1))
            torch.cuda.synchronize()
            stamps.append(time.perf_counter())
        c_end = counters(experts)

    copy_ms = [s.elapsed_time(e) for s, e in timer.pairs]
    timer.pairs.clear()
    prefill_ms, decode_ms = sum(copy_ms[:n_prefill_events]), sum(copy_ms[n_prefill_events:])
    agreement = (torch.stack(preds, dim=1) == ref).float().mean().item()

    intervals = [(b - a) * 1000 for a, b in zip(stamps, stamps[1:])]
    tpot = sum(intervals) / len(intervals) if intervals else None
    elapsed = stamps[-1] - start
    # Study-compatible hit rate: one access per (token, top-k rank) pair; an access is a
    # miss only if it triggered a PCIe load, so the other tokens sharing that expert in the
    # same forward are hits (exactly as in the study's per-token loop).
    accesses, misses = c_end["accesses"], c_end["misses"]
    lookups = c_end["lookups_hit"] + misses
    d_hits = c_end["lookups_hit"] - c_mid["lookups_hit"]
    d_misses = misses - c_mid["misses"]
    xfer_ms = prefill_ms + decode_ms
    return {
        "new_tokens": n,
        "total_transfers": misses,
        "hit_rate": (accesses - misses) / accesses if accesses else 0.0,
        "generated_tokens_per_s": n / elapsed,
        "ttft_ms": (stamps[0] - start) * 1000,
        "tpot_ms": tpot,
        "decode_tokens_per_s": 1000 / tpot if tpot else None,
        "token_intervals_ms": json.dumps(intervals),
        "timing_method": "synchronized_teacher_forced_replay",
        "elapsed_s": elapsed,
        "hits": accesses - misses,
        "misses": misses,
        "demand_loads": misses,
        "prefetch_loads": 0, "useful_prefetches": 0, "wasted_prefetches": 0,
        "evictions": sum(x.evictions() for x in experts),
        "predictions": 0, "skipped": 0,
        "gpu_exec": accesses, "cpu_exec": 0,
        "staging_ms": 0.0,  # copies go straight from pinned CPU memory, no staging copy
        **memory.metrics,
        "weight_h2d_bytes": c_end["bytes"],
        "demand_h2d_bytes": c_end["bytes"],
        "prefetch_h2d_bytes": 0,
        "eviction_wait_ms": 0.0,
        "demand_weight_copy_ms": xfer_ms,
        # Copies run on the compute stream, so every copy is fully exposed (a stall).
        "demand_load_wait_ms": xfer_ms,
        "prefetch_weight_copy_ms": 0.0, "prefetch_load_wait_ms": 0.0,
        "weight_copy_ms": xfer_ms,
        "exposed_load_wait_ms": xfer_ms,
        # All expert math is on the GPU: no CPU experts, no activation round trips.
        "cpu_expert_math_ms": 0.0,
        "activation_d2h_call_ms": 0.0, "activation_to_gpu_call_ms": 0.0,
        "activation_d2h_bytes": 0, "activation_h2d_source_bytes": 0,
        "activation_h2d_destination_bytes": 0,
        "prediction_lookup_ms": 0.0, "predictions_scored": 0, "top1_correct": 0,
        "accepted_predictions": 0, "accepted_correct": 0,
        "unused_prefetches_at_end": 0,
        # extras
        "prompt_tokens": inputs["input_ids"].shape[1],
        "hit_rate_per_lookup": c_end["lookups_hit"] / lookups if lookups else 0.0,
        "decode_hits": d_hits,
        "decode_misses": d_misses,
        "decode_hit_rate": d_hits / (d_hits + d_misses) if d_hits + d_misses else 0.0,
        "prefill_h2d_bytes": c_mid["bytes"],
        "decode_h2d_bytes": c_end["bytes"] - c_mid["bytes"],
        "prefill_transfer_ms": prefill_ms,
        "decode_transfer_ms": decode_ms,
        "agreement": agreement,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--study-csv", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--output-dir", default="results/vs_study_c128_t64")
    p.add_argument("--slots-per-layer", type=int, nargs="+", default=None,
                   help="LRU slots per layer; default = study cache_size / 16 (same GPU expert budget)")
    p.add_argument("--warmup", type=int, default=1, help="unrecorded generations per configuration")
    p.add_argument("--limit", type=int, default=0, help="only the first N prompts (smoke test)")
    a = p.parse_args()

    workload, study_columns, study_rows = load_workload(a.study_csv, a.manifest)
    if a.limit:
        workload = workload[:a.limit]
    study_caches = {int(r["cache_size"]) for r in study_rows}
    if a.slots_per_layer is None:
        if len(study_caches) != 1 or next(iter(study_caches)) % NUM_LAYERS:
            p.error(f"Cannot derive slots/layer from study cache sizes {study_caches}; pass --slots-per-layer")
        a.slots_per_layer = [next(iter(study_caches)) // NUM_LAYERS]
    tokens = {len(ids) for _, _, ids in workload}

    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        "protocol": "baseline-vs-study-profiled-v1",
        "model": MODEL_ID,
        "study_csv": str(a.study_csv), "study_csv_sha256": sha256(a.study_csv),
        "manifest": str(a.manifest), "manifest_sha256": sha256(a.manifest),
        "source_sha256": {f: sha256(f) for f in sorted(
            ["config.py", "offload.py", "expert_cache.py", "measure.py", "eval_vs_study.py"])},
        "prompts": len(workload), "tokens": sorted(tokens),
        "slots_per_layer": a.slots_per_layer, "warmup_per_config": a.warmup,
        "environment": {"python": platform.python_version(), "pytorch": torch.__version__,
                        "transformers": transformers.__version__,
                        "gpu": torch.cuda.get_device_name(0)},
    }
    meta_path = out / "run_meta.json"
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        for k in ("model", "study_csv_sha256", "manifest_sha256", "source_sha256", "tokens"):
            if old.get(k) != meta[k]:
                raise RuntimeError(f"{out} holds results from a different setup ({k}); use another --output-dir")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    csv_path = out / "profile_runs.csv"
    columns = study_columns + [c for c in EXTRA_COLUMNS if c not in study_columns]
    done = set()
    if csv_path.exists():
        with csv_path.open(newline="") as f:
            done = {(r["prompt_id"], int(r["slots_per_layer"])) for r in csv.DictReader(f)}
    f = csv_path.open("a", newline="")
    writer = csv.DictWriter(f, fieldnames=columns, restval="")
    if not done:
        writer.writeheader()

    tok = load_tokenizer()
    model = load_model()
    timer = TransferTimer()
    experts = []
    for layer in model.model.layers:
        layer.mlp.experts = OffloadedExperts(layer.mlp.experts)
        layer.mlp.experts.timer = timer
        experts.append(layer.mlp.experts)
    assert len(experts) == NUM_LAYERS
    torch.cuda.empty_cache()

    total = len(workload) * len(a.slots_per_layer)
    print(f"{len(workload)} prompts x {len(a.slots_per_layer)} configs; already complete: {len(done)}/{total}", flush=True)
    for slots in a.slots_per_layer:
        pending = [w for w in workload if (w[0], slots) not in done]
        if not pending:
            continue
        for x in experts:
            x.set_cache(slots)
        torch.cuda.empty_cache()
        for _ in range(a.warmup):
            run_prompt(model, tok, experts, timer, pending[0][1], pending[0][2])
        for prompt_id, prompt, ref_ids in pending:
            stats = run_prompt(model, tok, experts, timer, prompt, ref_ids)
            row = {
                "prompt_id": prompt_id, "cache_size": slots * NUM_LAYERS, "predictor": "none",
                "round": 1, "phase": "measured", "prefetch": "off",
                "new_token_ids": json.dumps(ref_ids),
                "system": "baseline", "policy": "lru_per_layer",
                "slots_per_layer": slots, "total_slots": slots * NUM_LAYERS,
                **stats,
            }
            writer.writerow(row)
            f.flush()
            done.add((prompt_id, slots))
            print(f"[{len(done)}/{total}] {prompt_id} slots/layer={slots}: "
                  f"{stats['elapsed_s']:.2f}s decode={stats['decode_tokens_per_s']:.2f} tok/s "
                  f"hit={stats['hit_rate']:.3f} agree={stats['agreement']:.3f}", flush=True)
    f.close()
    print(f"Saved {csv_path}", flush=True)


if __name__ == "__main__":
    main()
