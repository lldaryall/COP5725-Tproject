#!/usr/bin/env python3
"""Analyse the weeks 9-10 drift experiment (scripts/run_drift.sh).

    python3 scripts/analyze_drift.py SUMMARY.csv SERIES.csv [PLOT_DIR]

Prints three tables:

1. Throughput per configuration (median over seeds) for every index, with ALEX
   both with cost-model adaptation on ("alex") and off ("alex-noadapt"), and the
   two ratios that matter: adaptation on/off, and ALEX/B+ tree.
2. ALEX's structure at the end of each run, adaptation on vs off: data nodes,
   splits, expansions, retrains, root expansions, index size, p99 latency.
3. Stability over time from the per-window series: late/early throughput,
   worst window relative to the run's median, and the coefficient of variation
   across windows, with a heuristic verdict (steady / degrading / thrashing).
4. Hardware counters per operation (cycles, instructions, LLC / L1D / branch
   misses), when the runs recorded them.

With PLOT_DIR (needs matplotlib), also writes one PNG per configuration that
puts throughput windows above the cumulative restructuring counters, which is
how thrashing (throughput dips that line up with bursts of splits) is told
apart from graceful degradation (a smooth decline with little restructuring).
"""
import csv
import os
import statistics
import sys
from collections import defaultdict

# Verdict thresholds for table 3. They are heuristics, stated so they can be
# argued with: a run "degrades" if its last 10% of windows are below 75% of its
# first 10%, and "thrashes" if its window throughput varies by more than 25%
# (CV) with at least 5% of windows below half the run's median.
DEGRADE_RATIO = 0.75
THRASH_CV = 0.25
THRASH_DIP_SHARE = 0.05

SERIES_ORDER = ["stdmap", "btree", "alexref", "alex", "alex-noadapt"]
COLORS = {"stdmap": "#8c8c8c", "btree": "#4c78a8", "alexref": "#b279a2",
          "alex": "#e45756", "alex-noadapt": "#f2a541"}


def series_name(row):
    name = row["index"]
    return f"{name}-noadapt" if row["label"].endswith("|noadapt") else name


def config_name(row):
    return row["label"].split("|")[0]


def parse_counters(text):
    out = {}
    for part in filter(None, (text or "").split(";")):
        k, _, v = part.partition("=")
        try:
            out[k] = int(v)
        except ValueError:
            pass
    return out


def config_sort_key(cfg):
    """hot_w0.1 < hot_w0.01 < hot_w0.001 < drift_r0 < ... < regime_*."""
    family_order = {"hot": 0, "drift": 1, "regime": 2}
    family = cfg.split("_")[0]
    rest = cfg.split("_", 1)[1] if "_" in cfg else ""
    num = rest.lstrip("wr")
    try:
        val = float(num)
        # Hot ranges get narrower, i.e. harder, as the width shrinks.
        val = -val if family == "hot" else val
    except ValueError:
        val = rest
    return (family_order.get(family, 9), str(type(val)), val)


def med(xs):
    xs = list(xs)
    return statistics.median(xs) if xs else float("nan")


def fmt_ratio(a, b):
    return f"{a / b:6.2f}x" if a and b else f"{'-':>7}"


def load_summary(path):
    # (dataset, init, config) -> series -> [rows]
    groups = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(path, newline="")):
        groups[(r["dataset"], int(r["init_keys"]), config_name(r))][series_name(r)].append(r)
    return groups


def load_series(path):
    # (dataset, config) -> series -> window -> [(ops_done, mops, counters)]  one per seed
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in csv.DictReader(open(path, newline="")):
        out[(r["dataset"], config_name(r))][series_name(r)][int(r["window"])].append(
            (int(r["ops_done"]), float(r["window_mops"]), parse_counters(r["counters"])))
    return out


def split_runs(windows):
    """Rebuild the per-seed runs from window -> [one entry per seed]."""
    n_seeds = min(len(v) for v in windows.values())
    return [[windows[w][s][1] for w in sorted(windows)] for s in range(n_seeds)]


def stability(mops):
    k = max(1, len(mops) // 10)
    early, late = statistics.mean(mops[:k]), statistics.mean(mops[-k:])
    m = statistics.median(mops)
    cv = statistics.pstdev(mops) / statistics.mean(mops)
    dips = sum(x < 0.5 * m for x in mops) / len(mops)
    if cv > THRASH_CV and dips >= THRASH_DIP_SHARE:
        verdict = "thrashing"
    elif late / early < DEGRADE_RATIO:
        verdict = "degrading"
    else:
        verdict = "steady"
    return late / early, min(mops) / m, cv, dips, verdict


def print_tables(summary, series):
    errors = sum(int(r["errors"]) for g in summary.values() for rows in g.values() for r in rows)
    fallbacks = sum(int(r["fallbacks"] or 0) for g in summary.values() for rows in g.values()
                    for r in rows)
    present = [s for s in SERIES_ORDER
               if any(s in g for g in summary.values())]
    seeds = max(len(rows) for g in summary.values() for rows in g.values())
    cases = sorted({(d, n) for d, n, _ in summary})

    for d, n in cases:
        cfgs = sorted({c for dd, nn, c in summary if (dd, nn) == (d, n)}, key=config_sort_key)
        print(f"\n=== {d}, {n:,} keys bulk loaded, 50% inserts "
              f"(median of up to {seeds} seeds) ===\n")

        print("1. Throughput (Mops/s)\n")
        hdr = f"{'config':16}" + "".join(f"{s:>14}" for s in present) + \
              f"{'adapt/noadapt':>15}{'ALEX/B+':>9}"
        print(hdr)
        print("-" * len(hdr))
        for c in cfgs:
            g = summary[(d, n, c)]
            tp = {s: med(float(r["throughput_mops"]) for r in g[s]) if s in g else None
                  for s in present}
            line = f"{c:16}" + "".join(
                f"{tp[s]:14.2f}" if tp[s] is not None else f"{'-':>14}" for s in present)
            line += f"{fmt_ratio(tp.get('alex'), tp.get('alex-noadapt')):>15}"
            line += f"{fmt_ratio(tp.get('alex'), tp.get('btree')):>9}"
            print(line)

        if any("alex" in summary[(d, n, c)] for c in cfgs):
            print("\n2. ALEX structure at the end of the run (on = adaptation on, off = --alex-adapt 0)\n")
            cols = [("data nodes", "data_nodes"), ("splits", None), ("expansions", "expansions"),
                    ("retrains", "expand_and_retrains"), ("root exp", "root_expansions")]
            hdr = f"{'config':16}" + "".join(f"{n_:>18}" for n_, _ in cols) + \
                  f"{'index MB':>16}{'p99 ns':>14}"
            print(hdr)
            print(f"{'':16}" + f"{'on / off':>18}" * len(cols) + f"{'on / off':>16}{'on / off':>14}")
            print("-" * len(hdr))
            for c in cfgs:
                g = summary[(d, n, c)]
                if "alex" not in g or "alex-noadapt" not in g:
                    continue

                def counter(s, key):
                    vals = []
                    for r in g[s]:
                        cn = parse_counters(r["counters"])
                        vals.append(cn.get("downward_splits", 0) + cn.get("sideways_splits", 0)
                                    if key is None else cn.get(key, 0))
                    return med(vals)

                line = f"{c:16}"
                for _, key in cols:
                    line += f"{counter('alex', key):>9.0f} / {counter('alex-noadapt', key):<6.0f}"
                ib = [med(float(r["index_bytes"]) for r in g[s]) / 1e6 for s in ("alex", "alex-noadapt")]
                p99 = [med(float(r["p99_ns"]) for r in g[s]) for s in ("alex", "alex-noadapt")]
                line += f"{ib[0]:>7.1f} / {ib[1]:<6.1f}{p99[0]:>6.0f} / {p99[1]:<5.0f}"
                print(line)

        print("\n3. Stability over the run's windows (median over seeds)\n")
        hdr = f"{'config':16}{'series':14}{'late/early':>11}{'min/median':>11}{'CV':>7}" \
              f"{'dips':>7}  verdict"
        print(hdr)
        print("-" * len(hdr))
        for c in cfgs:
            for s in present:
                windows = series.get((d, c), {}).get(s)
                if not windows:
                    continue
                stats = [stability(run) for run in split_runs(windows)]
                le, mm, cv, dips = (med(x[i] for x in stats) for i in range(4))
                verdicts = [x[4] for x in stats]
                verdict = max(set(verdicts), key=verdicts.count)
                if len(set(verdicts)) > 1:
                    verdict += f" ({verdicts.count(verdict)}/{len(verdicts)} seeds)"
                print(f"{c:16}{s:14}{le:11.2f}{mm:11.2f}{cv:7.2f}{dips:7.0%}  {verdict}")

        # Hardware counters, when the runs had them (Linux with perf access).
        def counter(rows, col):
            vals = [float(r[col]) for r in rows if r.get(col)]
            return med(vals) if vals else None

        if any(counter(rows, "cycles_per_op") is not None
               for (dd, nn, _), g in summary.items() if (dd, nn) == (d, n)
               for rows in g.values()):
            print("\n4. Hardware counters per operation (median over seeds; user space, "
                  "timed loop only)\n")
            cols = [("cycles_per_op", "cycles", 0), ("instr_per_op", "instr", 0),
                    ("llc_miss_per_op", "LLC miss", 2), ("l1d_miss_per_op", "L1D miss", 2),
                    ("branch_miss_per_op", "br miss", 2)]
            print(f"{'config':16}{'series':14}" + "".join(f"{h:>10}" for _, h, _ in cols))
            print("-" * (30 + 10 * len(cols)))
            for c in cfgs:
                g = summary[(d, n, c)]
                for s in present:
                    if s not in g or counter(g[s], "cycles_per_op") is None:
                        continue
                    vals = [counter(g[s], col) for col, _, _ in cols]
                    print(f"{c:16}{s:14}" + "".join(
                        f"{v:>10.{p}f}" if v is not None else f"{'-':>10}"
                        for v, (_, _, p) in zip(vals, cols)))

    print(f"\nverdicts: degrading = last 10% of windows < {DEGRADE_RATIO:.0%} of first 10%; "
          f"thrashing = CV > {THRASH_CV} and >= {THRASH_DIP_SHARE:.0%} of windows "
          f"below half the median.")
    print("dips = share of windows below half the run's median throughput.")
    print(f"\nlookup/verification errors across all runs: {errors}; "
          f"insert draws that fell back to the dataset pool: {fallbacks}")


def plot(series, plot_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plots", file=sys.stderr)
        return
    os.makedirs(plot_dir, exist_ok=True)
    for (d, c), by_series in sorted(series.items(), key=lambda x: (x[0][0], config_sort_key(x[0][1]))):
        fig, (ax, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True,
                                      gridspec_kw={"height_ratios": [3, 2]})
        for s in SERIES_ORDER:
            if s not in by_series:
                continue
            w = by_series[s]
            xs = [med(e[0] for e in w[i]) / 1e6 for i in sorted(w)]
            ys = [med(e[1] for e in w[i]) for i in sorted(w)]
            ax.plot(xs, ys, color=COLORS[s], lw=1.6, label=s)
            if s.startswith("alex"):
                cum = lambda key: [med(e[2].get(key, 0) for e in w[i]) for i in sorted(w)]
                splits = [a + b for a, b in zip(cum("downward_splits"), cum("sideways_splits"))]
                ls = "-" if s == "alex" else "--"
                ax2.plot(xs, splits, color=COLORS[s], ls=ls, lw=1.6, label=f"{s} splits")
                ax2.plot(xs, cum("expansions"), color=COLORS[s], ls=ls, lw=0.9, alpha=0.6,
                         label=f"{s} expansions")
        ax.set_ylabel("window throughput (Mops/s)")
        ax.set_ylim(bottom=0)
        ax.set_title(f"{c} on {d} (median of seeds per window)")
        ax.legend(frameon=False, fontsize=8, ncol=len(by_series))
        ax.grid(alpha=0.25)
        ax2.set_xlabel("operations done (millions)")
        ax2.set_ylabel("cumulative events")
        ax2.grid(alpha=0.25)
        if ax2.lines:
            ax2.legend(frameon=False, fontsize=7, ncol=2)
        fig.tight_layout()
        name = f"{d.replace(':', '_').replace('/', '_')}_{c}.png"
        fig.savefig(os.path.join(plot_dir, name), dpi=110)
        plt.close(fig)
    print(f"plots written to {plot_dir}/")


def main(argv):
    if len(argv) not in (3, 4):
        sys.exit(__doc__)
    summary = load_summary(argv[1])
    series = load_series(argv[2])
    print_tables(summary, series)
    if len(argv) == 4:
        plot(series, argv[3])


if __name__ == "__main__":
    main(sys.argv)
