"""End-to-end speed table: baseline vs each study configuration, same prompts.

Each study run is a benchmark_persistent.py / benchmark_profiled.py output dir
(<dir>/<prompt_id>/cache<C>/<predictor>/runs.csv). Each one contributes a
"no prefetch" and a "prefetch" row unless one is picked with @off / @on.

  python3 speed_table.py --prompts 100 \
      --baseline results/vs_study_c128_t64/profile_runs.csv \
      --run "gpu6, old loop=../moe-directed-indepedent-study/results/final_gpu6_nn_c128_t64_v1" \
      --run "gpu8, top-8 prefetch=../moe-directed-indepedent-study/results/final_gpu8opt_top8_nn_c128_t64_v1@on"

Values are means over the prompts; speedups are ratios of mean total time.
Standard library only.
"""
import argparse
import csv
import json
import statistics
from pathlib import Path

MANIFEST = "../moe-directed-indepedent-study/data/prompts/robust_eval_200_v1.jsonl"
PREFETCH_LABEL = {"off": "no prefetch", "on": "prefetch"}


def parse_run(arg):
    label, rest = arg.split("=", 1)
    path, _, which = rest.partition("@")
    if which not in ("", "off", "on"):
        raise SystemExit(f"Bad prefetch selector in {arg!r}; use @off or @on")
    return label, Path(path), [which] if which else ["off", "on"]


def study_rows(run_dir, prompt_ids, cache_size, predictor):
    out = {"off": {}, "on": {}}
    missing = []
    for pid in prompt_ids:
        runs = run_dir / pid / f"cache{cache_size}" / predictor / "runs.csv"
        if not (runs.parent / "summary.json").exists():
            missing.append(pid)
            continue
        with runs.open(newline="") as f:
            for r in csv.DictReader(f):
                out[r["prefetch"]][pid] = r
    return out, missing


def stats(rows):
    def mean(key):
        return statistics.mean(float(r[key]) for r in rows)
    return {"ttft_s": mean("ttft_ms") / 1000, "decode": mean("decode_tokens_per_s"), "total": mean("elapsed_s")}


def box_table(header, rows):
    widths = [max(len(str(x)) for x in col) for col in zip(header, *rows)]
    line = lambda l, m, r: l + m.join("─" * (w + 2) for w in widths) + r
    fmt = lambda cells: "│" + "│".join(f" {str(c):<{w}} " for c, w in zip(cells, widths)) + "│"
    out = [line("┌", "┬", "┐"), fmt(header)]
    for row in rows:
        out += [line("├", "┼", "┤"), fmt(row)]
    out.append(line("└", "┴", "┘"))
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", default=[], help="LABEL=DIR[@off|@on], in table order")
    p.add_argument("--baseline", help="baseline profile_runs.csv (eval_vs_study.py)")
    p.add_argument("--prompts", type=int, default=100, help="first N prompts of the manifest")
    p.add_argument("--manifest", default=MANIFEST)
    p.add_argument("--cache-size", type=int, default=128)
    p.add_argument("--predictor", default="nn")
    p.add_argument("--reference", help="label of the row that speedups are measured against "
                                       "(default: first study row)")
    p.add_argument("--out", help="also write the table to this file")
    a = p.parse_args()

    prompt_ids = [json.loads(l)["id"] for l in Path(a.manifest).read_text().splitlines() if l.strip()][:a.prompts]
    table = []  # (label, stats)

    if a.baseline:
        with open(a.baseline, newline="") as f:
            rows = {r["prompt_id"]: r for r in csv.DictReader(f) if r["prompt_id"] in prompt_ids}
        missing = [pid for pid in prompt_ids if pid not in rows]
        if missing:
            raise SystemExit(f"Baseline is missing {len(missing)} of the {len(prompt_ids)} prompts")
        table.append(("Baseline: LRU 8/layer, all experts on GPU", stats(rows.values())))

    for arg in a.run:
        label, run_dir, which = parse_run(arg)
        rows, missing = study_rows(run_dir, prompt_ids, a.cache_size, a.predictor)
        if missing:
            raise SystemExit(f"{label}: {len(missing)} of {len(prompt_ids)} prompts not complete in {run_dir}")
        for w in which:
            name = f"{label}, {PREFETCH_LABEL[w]}" if len(which) > 1 or "prefetch" not in label else label
            table.append((name, stats(rows[w].values())))

    if not table:
        raise SystemExit("Nothing to show; pass --baseline and/or --run")
    study = [t for t in table if not t[0].startswith("Baseline")]
    reference = next((t for t in table if t[0] == a.reference), study[0] if study else table[0])
    baseline = next((t for t in table if t[0].startswith("Baseline")), None)

    header = ["", "TTFT", "Decode", "Total per prompt", "Speedup*"]
    if baseline:
        header.append("vs baseline")
    rows = []
    for label, s in table:
        row = [label, f"{s['ttft_s']:.2f} s", f"{s['decode']:.1f} tok/s", f"{s['total']:.2f} s",
               f"{reference[1]['total'] / s['total']:.2f}x"]
        if baseline:
            row.append(f"{baseline[1]['total'] / s['total']:.2f}x as fast" if s is not baseline[1] else "—")
        rows.append(row)
    text = (f"Prompts: first {len(prompt_ids)} of {Path(a.manifest).name} ({prompt_ids[0]}..{prompt_ids[-1]}), "
            f"64 tokens, cold cache per prompt. Means over prompts.\n" + box_table(header, rows)
            + f"\n* total-time speedup relative to: {reference[0]}")
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
