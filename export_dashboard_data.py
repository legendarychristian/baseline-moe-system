"""Export the optimization log's numbers for the dashboard (speed.json, breakdown.json).

Reads the same run directories as speed_table.py. Each output is {rows, meta}; meta
carries this script's own text so readers can see how every number was computed.

  python3 export_dashboard_data.py --out results/dashboard --prompts 100

A run that has not finished the first N prompts is reported on the prompts it has,
with status "in progress (k/N)"; a run with none is "queued".
Standard library only.
"""
import argparse
import csv
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

STUDY = Path("../moe-directed-indepedent-study")
MANIFEST = STUDY / "data/prompts/robust_eval_200_v1.jsonl"
BASELINE = Path("results/vs_study_c128_t64/profile_runs.csv")
R = STUDY / "results"

# (iteration, configuration, prefetch label, run dir or "baseline", prefetch rows to read)
CONFIGS = [
    ("#0", "Baseline: per-layer LRU, all experts on GPU", "none", "baseline", None),
    ("#1", "gpu6, original per-token loop", "none", R / "final_gpu6_nn_c128_t64_v1", "off"),
    ("#1", "gpu6, original per-token loop", "top-1", R / "final_gpu6_nn_c128_t64_v1", "on"),
    ("#2", "gpu6, grouped executor", "none", R / "final_gpu6grp_nn_c128_t64_v1", "off"),
    ("#2", "gpu6, grouped executor", "top-1", R / "final_gpu6grp_nn_c128_t64_v1", "on"),
    ("#3", "gpu8, grouped executor", "none", R / "final_gpu8_nn_c128_t64_v1", "off"),
    ("#3", "gpu8, grouped executor", "top-1", R / "final_gpu8_nn_c128_t64_v1", "on"),
    ("#4", "gpu8 + host-overhead fixes", "none", R / "final_gpu8opt_top1_nn_c128_t64_v1", "off"),
    ("#4", "gpu8 + host-overhead fixes", "top-1", R / "final_gpu8opt_top1_nn_c128_t64_v1", "on"),
    ("#5", "gpu8 + host-overhead fixes", "top-8", R / "final_gpu8opt_top8_nn_c128_t64_v1", "on"),
    ("#6", "gpu8 + host fixes + pinned experts", "none", R / "final_gpu8pin_top8_nn_c128_t64_v1", "off"),
    ("#6", "gpu8 + host fixes + pinned experts", "top-8", R / "final_gpu8pin_top8_nn_c128_t64_v1", "on"),
    ("#8a", "#6 + one index upload per layer", "none", R / "final_gpu8idx_nn_c128_t64_v2", "off"),
    ("#8b", "#8a + uncached decode experts on CPU (34% of misses to GPU)", "none",
     R / "final_misscpu_s0.34_nn_c128_t64_v2", "off"),
]
REFERENCE = ("#1", "none")  # speedups are relative to the original system without prefetch


def prompt_ids(n):
    return [json.loads(l)["id"] for l in MANIFEST.read_text().splitlines() if l.strip()][:n]


def study_runs(run_dir, ids, prefetch):
    out = []
    for pid in ids:
        case = run_dir / pid / "cache128" / "nn"
        if (case / "summary.json").exists():
            with (case / "runs.csv").open(newline="") as f:
                out += [r for r in csv.DictReader(f) if r["prefetch"] == prefetch]
    return out


def baseline_runs(ids):
    with BASELINE.open(newline="") as f:
        rows = {r["prompt_id"]: r for r in csv.DictReader(f)}
    return [rows[pid] for pid in ids if pid in rows]


def mean(rows, key, scale=1.0):
    return round(statistics.mean(float(r[key]) for r in rows) * scale, 3) if rows else None


def speed_rows(n):
    ids = prompt_ids(n)
    rows = []
    for iteration, config, prefetch, source, which in CONFIGS:
        runs = baseline_runs(ids) if source == "baseline" else study_runs(source, ids, which)
        status = "complete" if len(runs) == n else f"in progress ({len(runs)}/{n})" if runs else "queued"
        rows.append({
            "iteration": iteration, "configuration": config, "prefetch": prefetch,
            "label": f"{iteration} {config}, " + ("no prefetch" if prefetch == "none" else f"{prefetch} prefetch"),
            "prompts": len(runs), "status": status,
            "ttft_s": mean(runs, "ttft_ms", 1 / 1000), "decode_tok_s": mean(runs, "decode_tokens_per_s"),
            "total_s": mean(runs, "elapsed_s"),
            "staging_s": mean(runs, "staging_ms", 1 / 1000) if source != "baseline" else 0.0,
            "cpu_expert_runs": mean(runs, "cpu_exec") if source != "baseline" else 0.0,
            "expert_loads": mean(runs, "demand_loads") if source == "baseline" else (
                round(mean(runs, "demand_loads") + mean(runs, "prefetch_loads"), 1) if runs else None),
            "run_dir": "baseline-moe-system/" + str(BASELINE) if source == "baseline"
                       else str(source).replace("../", ""),
        })
    ref = next(r for r in rows if (r["iteration"], r["prefetch"]) == REFERENCE)
    base = rows[0]
    for r in rows:
        ok = r["total_s"] is not None
        r["speedup_vs_original"] = round(ref["total_s"] / r["total_s"], 2) if ok and ref["total_s"] else None
        r["speed_vs_baseline"] = round(base["total_s"] / r["total_s"], 2) if ok and base["total_s"] else None
    return rows


def breakdown_rows(n):
    """Where the time goes, from the profiled runs (instrumented, so totals run higher)."""
    ids = prompt_ids(n)
    rows = []
    prof = R / "final_gpu6_nn_c128_t64_profiled_v1/profile_runs.csv"
    with prof.open(newline="") as f:
        gpu6 = [r for r in csv.DictReader(f) if r["prompt_id"] in ids]
    for prefetch, label in (("off", "no prefetch"), ("on", "top-1 prefetch")):
        rs = [r for r in gpu6 if r["prefetch"] == prefetch]
        parts = {
            "CPU expert math": mean(rs, "cpu_expert_math_ms", 1 / 1000),
            "Staging copies": mean(rs, "staging_ms", 1 / 1000),
            "Waiting on expert loads": mean(rs, "exposed_load_wait_ms", 1 / 1000),
            "Predictor lookup": mean(rs, "prediction_lookup_ms", 1 / 1000),
        }
        parts["Everything else"] = round(mean(rs, "elapsed_s") - sum(parts.values()), 3)
        rows += [{"configuration": f"#1 gpu6, original loop, {label} (profiled)", "component": k, "seconds": v,
                  "prompts": len(rs)} for k, v in parts.items()]
    base = baseline_runs(ids)
    parts = {"CPU expert math": 0.0, "Staging copies": 0.0,
             "Waiting on expert loads": mean(base, "exposed_load_wait_ms", 1 / 1000), "Predictor lookup": 0.0}
    parts["Everything else"] = round(mean(base, "elapsed_s") - sum(parts.values()), 3)
    rows += [{"configuration": "#0 Baseline LRU", "component": k, "seconds": v, "prompts": len(base)}
             for k, v in parts.items()]
    return rows


def write(path, rows, inputs, n):
    meta = [
        {"label": "export_dashboard_data.py", "value": Path(__file__).read_text(), "type": "code", "lang": "python"},
        {"label": "Inputs", "value": inputs},
        {"label": "Prompts", "value": f"first {n} of {MANIFEST.name}"},
        {"label": "Exported", "value": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")},
    ]
    path.write_text(json.dumps({"rows": rows, "meta": meta}, indent=1) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="results/dashboard")
    p.add_argument("--prompts", type=int, default=100)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = "; ".join(sorted({str(c[3]).replace("../", "") for c in CONFIGS if c[3] != "baseline"}))
    write(out / "speed.json", speed_rows(a.prompts),
          f"{BASELINE} (baseline); study timing runs (runs.csv per prompt): {runs}", a.prompts)
    write(out / "breakdown.json", breakdown_rows(a.prompts),
          "moe-directed-indepedent-study/results/final_gpu6_nn_c128_t64_profiled_v1/profile_runs.csv; "
          f"{BASELINE}", a.prompts)
    for r in speed_rows(a.prompts):
        print(f"{r['label']:<62} {r['status']:<22} total={r['total_s']}")


if __name__ == "__main__":
    main()
