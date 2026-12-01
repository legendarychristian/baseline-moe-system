"""Compare the study's profiled run against the baseline run on the same prompts.

Both inputs are profile_runs.csv files with the study's column schema
(the baseline one is written by eval_vs_study.py). Rows are paired by
prompt_id, and only prompts present in both are compared.

Usage:
  python compare.py \
      --study    ../moe-directed-indepedent-study/results/final_gpu6_nn_c128_t64_profiled_v1/profile_runs.csv \
      --baseline results/vs_study_c128_t64/profile_runs.csv \
      --out      results/vs_study_c128_t64

Writes comparison.md (tables) and comparison.csv (one row per system x metric).
Standard library only.
"""
import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

GiB, GB = 2**30, 1e9


def f(row, key):
    v = row.get(key, "")
    return float(v) if v not in ("", None) else 0.0


def io_total_ms(r):
    # Time the generation spends blocked on data movement:
    #   exposed_load_wait_ms  GPU compute stream stalled waiting for an expert copy
    #   staging_ms            host memcpy of expert weights into pinned buffers (study only)
    #   activation_*_call_ms  hidden-state round trips for CPU-executed experts (study only);
    #                         a host-blocking call, so it also absorbs pending GPU work
    return (f(r, "exposed_load_wait_ms") + f(r, "staging_ms")
            + f(r, "activation_d2h_call_ms") + f(r, "activation_to_gpu_call_ms"))


# (group, label, getter, higher_is_better)
METRICS = [
    ("Inference speed", "Decode throughput (tok/s)", lambda r: f(r, "decode_tokens_per_s"), True),
    ("Inference speed", "End-to-end throughput (tok/s)", lambda r: f(r, "generated_tokens_per_s"), True),
    ("Inference speed", "Time to first token (ms)", lambda r: f(r, "ttft_ms"), False),
    ("Inference speed", "Time per output token (ms)", lambda r: f(r, "tpot_ms"), False),
    ("Inference speed", "Total generation time (s)", lambda r: f(r, "elapsed_s"), False),
    ("Cache", "Hit rate (per token-expert access)", lambda r: f(r, "hit_rate"), True),
    ("Cache", "Expert loads (count)", lambda r: f(r, "total_transfers"), False),
    ("Cache", "Evictions (count)", lambda r: f(r, "evictions"), False),
    ("I/O overhead", "Expert weights moved CPU->GPU (GB)", lambda r: f(r, "weight_h2d_bytes") / GB, False),
    ("I/O overhead", "Expert bytes per generated token (MB)",
     lambda r: f(r, "weight_h2d_bytes") / 1e6 / f(r, "new_tokens"), False),
    ("I/O overhead", "Expert copy time on GPU (ms)", lambda r: f(r, "weight_copy_ms"), False),
    ("I/O overhead", "Exposed expert-load stall (ms)", lambda r: f(r, "exposed_load_wait_ms"), False),
    ("I/O overhead", "Pinned staging copies (ms)", lambda r: f(r, "staging_ms"), False),
    ("I/O overhead", "Activation transfer calls (ms)",
     lambda r: f(r, "activation_d2h_call_ms") + f(r, "activation_to_gpu_call_ms"), False),
    ("I/O overhead", "Total I/O overhead (ms)", io_total_ms, False),
    ("I/O overhead", "I/O overhead share of generation (%)",
     lambda r: 100 * io_total_ms(r) / (1000 * f(r, "elapsed_s")), False),
    ("Memory", "GPU peak allocated (GiB)", lambda r: f(r, "gpu_peak_allocated_bytes") / GiB, False),
    ("Memory", "GPU peak reserved (GiB)", lambda r: f(r, "gpu_peak_reserved_bytes") / GiB, False),
    ("Memory", "CPU RSS peak, sampled (GiB)", lambda r: f(r, "cpu_rss_peak_sampled_bytes") / GiB, False),
]


def load(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def study_source(arg):
    """'LABEL=PATH' or 'PATH'; the default label is the scheduler and prefetch top-k from
    the run's matrix_plan.json, or the results folder name if that is ambiguous."""
    if "=" in arg:
        label, path = arg.split("=", 1)
        return path, label
    plan_path = Path(arg).parent / "matrix_plan.json"
    plan = json.loads(plan_path.read_text()) if plan_path.exists() else {}
    if "scheduler" not in plan:
        return arg, Path(arg).parent.name
    return arg, f"{plan['scheduler']} top{plan.get('prefetch_topk', 1)}"


def system_name(r, label):
    if r.get("system") == "baseline":
        return f"baseline LRU {r['slots_per_layer']}/layer ({r['cache_size']} total)"
    return f"study {label} {r['predictor']} c{r['cache_size']} prefetch={r['prefetch']}"


def pct(xs, q):
    xs = sorted(xs)
    i = (len(xs) - 1) * q
    lo, hi = int(i), min(int(i) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def fmt(x):
    a = abs(x)
    return f"{x:.0f}" if a >= 1000 else f"{x:.1f}" if a >= 100 else f"{x:.2f}" if a >= 1 else f"{x:.3f}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--study", required=True, nargs="+",
                   help="one or more study profile_runs.csv, optionally as LABEL=PATH")
    p.add_argument("--baseline", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    by_system = defaultdict(dict)  # system -> prompt_id -> row
    sources = [study_source(arg) for arg in a.study] + [(a.baseline, None)]
    if len({label for _, label in sources}) != len(sources):
        raise SystemExit("Two study CSVs got the same label; pass them as LABEL=PATH")
    for path, label in sources:
        for r in load(path):
            if r.get("phase", "measured") != "measured":
                continue
            name = system_name(r, label)
            if r["prompt_id"] in by_system[name]:
                raise RuntimeError(f"Duplicate row for {name} / {r['prompt_id']}")
            by_system[name][r["prompt_id"]] = r
    systems = sorted(by_system, key=lambda s: (not s.startswith("baseline"), s))
    baselines = [s for s in systems if s.startswith("baseline")]
    studies = [s for s in systems if not s.startswith("baseline")]
    if not baselines or not studies:
        raise SystemExit("Need at least one baseline and one study system")

    common = set.intersection(*(set(v) for v in by_system.values()))
    if not common:
        raise SystemExit("No prompts in common")
    # Same work in every system: identical generated token ids per prompt.
    for pid in common:
        ids = {by_system[s][pid]["new_token_ids"].replace(" ", "") for s in systems}
        if len(ids) != 1:
            raise RuntimeError(f"Token ids differ between systems for {pid}")
    prompts = sorted(common)

    lines = [
        "# Baseline vs study: profiled comparison", "",
        *[f"- Study CSV ({label}): `{path}`" for path, label in sources[:-1]], f"- Baseline CSV: `{a.baseline}`",
        f"- Prompts compared: **{len(prompts)}** (paired by prompt_id; identical token ids verified)",
        f"- Tokens per prompt: {sorted({by_system[s][p]['new_tokens'] for s in systems for p in prompts})}",
    ]
    agree = [f(by_system[b][p], "agreement") for b in baselines for p in prompts]
    lines.append(f"- Baseline greedy agreement with the replayed study tokens: mean {statistics.mean(agree):.2%}")
    lines.append("")

    out_rows = []
    group = None
    for g, label, get, higher in METRICS:
        if g != group:
            group = g
            lines += ["", f"## {g}", "", "| Metric | System | Mean | Median | P10 | P90 |", "|---|---|---|---|---|---|"]
        for s in systems:
            xs = [get(by_system[s][pid]) for pid in prompts]
            stats = {"mean": statistics.mean(xs), "median": statistics.median(xs),
                     "p10": pct(xs, 0.10), "p90": pct(xs, 0.90)}
            out_rows.append({"group": g, "metric": label, "system": s, "n": len(xs), **stats})
            lines.append(f"| {label} | {s} | {fmt(stats['mean'])} | {fmt(stats['median'])} | "
                         f"{fmt(stats['p10'])} | {fmt(stats['p90'])} |")
    lines.append("")

    # Head-to-head: each study system vs each baseline, paired per prompt.
    lines += ["## Head-to-head (paired per prompt)", "",
              "Ratio = study / baseline of the per-prompt values (median over prompts). "
              "Study better = share of prompts where the study is better.", ""]
    for st in studies:
        for b in baselines:
            lines += [f"### {st}  vs  {b}", "",
                      "| Metric | Study median | Baseline median | Median ratio | Study better |",
                      "|---|---|---|---|---|"]
            for g, label, get, higher in METRICS:
                sv = [get(by_system[st][pid]) for pid in prompts]
                bv = [get(by_system[b][pid]) for pid in prompts]
                ratios = [x / y for x, y in zip(sv, bv) if y]
                wins = sum((x > y) if higher else (x < y) for x, y in zip(sv, bv))
                ratio = f"{statistics.median(ratios):.2f}x" if len(ratios) == len(prompts) else "n/a (baseline 0)"
                lines.append(f"| {label} | {fmt(statistics.median(sv))} | {fmt(statistics.median(bv))} | "
                             f"{ratio} | {wins}/{len(prompts)} |")
                out_rows.append({"group": "head-to-head", "metric": label, "system": f"{st} vs {b}",
                                 "n": len(prompts), "mean": "", "median": statistics.median(ratios) if ratios else "",
                                 "p10": "", "p90": "", "study_better": wins})
            lines.append("")

    lines += [
        "## Notes on comparability", "",
        "- **Same model, prompts, tokens, GPU expert budget**: OLMoE-1B-7B-0924-Instruct; the study's 128-expert "
        "shared cache vs. 16 per-layer LRU caches of 8 slots (128 experts). GPU peak allocated is the fair "
        "memory comparison.",
        "- **Hit rate** counts one access per (token, top-k expert) pair routed to a GPU cache. The study's gpu6 "
        "scheduler routes only ranks 0-5 to the cache (ranks 6-7 run on CPU), the baseline routes all 8. "
        "`hit_rate_per_lookup` and `decode_hit_rate` in the baseline CSV give per-forward and decode-only views.",
        "- **Generation**: the study free-runs HF `generate`; the baseline replays the study's tokens with a manual "
        "prefill + decode loop (teacher forcing). Both synchronize CUDA and timestamp after every token.",
        "- **I/O**: baseline copies run on the compute stream, so copy time = exposed stall. The study copies on a "
        "side stream; only `exposed_load_wait_ms` stalls compute. Activation-transfer call times are host-blocking "
        "and include waiting for queued GPU work, so they are an upper bound on pure transfer time.",
        "- **GPU peak reserved** reflects the PyTorch caching allocator after loading the full model to GPU and then "
        "offloading experts. It depends on loading procedure more than on the cache design.",
        "- **Not comparable / not available for the baseline**: prediction metrics (no predictor), prefetch "
        "metrics (no prefetching), `gpu_expert_ms` and `host_enqueue_ms` (not instrumented), CPU expert math "
        "(baseline runs every expert on GPU).",
    ]

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.md").write_text("\n".join(lines) + "\n")
    with (out / "comparison.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["group", "metric", "system", "n", "mean", "median", "p10", "p90",
                                           "study_better"], restval="")
        w.writeheader()
        w.writerows(out_rows)
    print("\n".join(lines))
    print(f"\nSaved {out / 'comparison.md'} and {out / 'comparison.csv'}")


if __name__ == "__main__":
    main()
