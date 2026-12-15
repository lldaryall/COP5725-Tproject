#!/usr/bin/env bash
# Weeks 9-10 extension experiments: sweep the rate of distribution shift and
# record throughput over time (results/drift_series.csv) to separate graceful
# degradation from thrashing.
#
# ALEX is run twice per configuration: with cost-model-driven adaptation on,
# and with it off (--alex-adapt 0, labelled "...|noadapt"). That ablation is
# what tells ALEX's adaptivity apart from the Gapped Array's own tolerance for
# inserts; the adaptation counters in the `counters` column (expansions,
# expand_and_retrains, downward_splits, sideways_splits, root_expansions)
# line up with the throughput windows in the series file.
#
# Set INDEXES to include alexref for a side-by-side with the authors' ALEX
# (needs scripts/fetch_alex_reference.sh and `make reference`, x86 only).
#
# Other knobs: SEEDS="42 43 44" repeats every run per seed; ALEX_NODE_BYTES sets
# ALEX's max node size (default 16 MB); BENCH=path skips the make step and uses
# that binary (e.g. BENCH=build/Release/bench.exe for an MSVC build);
# NOADAPT=skip|only splits ALEX's adaptive runs from its ablation runs (see run).
# Analyse with: python3 scripts/analyze_drift.py "$SUM" "$SER" [plot-dir]
set -euo pipefail
cd "$(dirname "$0")/.."
DS=${DS:-synthetic:lognormal}
INIT=${INIT:-1000000}
OPS=${OPS:-2000000}
INDEXES=${INDEXES:-"stdmap btree alex"}
SEEDS=${SEEDS:-42}
ALEX_NODE_BYTES=${ALEX_NODE_BYTES:-16777216}
SUM=${SUM:-results/drift.csv}
SER=${SER:-results/drift_series.csv}
common=(--dataset "$DS" --n $((INIT + OPS)) --init "$INIT" --ops "$OPS" --insert-frac 0.5
        --csv "$SUM" --series "$SER")

if [[ -n ${BENCH:-} ]]; then
  :
elif [[ $INDEXES == *alexref* ]]; then
  make -s reference
  BENCH=./build/bench_ref   # bench_ref also provides every other index
else
  make -s build/bench
  BENCH=./build/bench
fi

# Runs one configuration per seed, and for ALEX repeats it with adaptation off.
# NOADAPT=both (default) runs both; NOADAPT=skip only the adaptive run;
# NOADAPT=only only the ablation (so the slow ablation runs can go in parallel
# jobs while the quick ones run alone on a quiet machine).
NOADAPT=${NOADAPT:-both}
case $NOADAPT in both|skip|only) ;; *) echo "NOADAPT must be both, skip or only" >&2; exit 2 ;; esac
run() {
  local idx=$1 label=$2
  shift 2
  local extra=()
  [[ $idx == alex* ]] && extra=(--alex-max-node-bytes "$ALEX_NODE_BYTES")
  for seed in $SEEDS; do
    if [[ $idx != alex || $NOADAPT != only ]]; then
      "$BENCH" --index "$idx" "${common[@]}" "$@" "${extra[@]}" --seed "$seed" --label "$label"
    fi
    if [[ $idx == alex && $NOADAPT != skip ]]; then
      "$BENCH" --index "$idx" "${common[@]}" "$@" "${extra[@]}" --seed "$seed"           --alex-adapt 0 --label "$label|noadapt"
    fi
  done
}

for idx in $INDEXES; do
  # Hot range: share of inserts hitting a narrow slice ramps 0 -> 100%.
  for w in 0.1 0.01 0.001; do
    run "$idx" "hot_w$w" --pattern hotrange --hot-width "$w"
  done
  # Drift: insert centre moves at a controlled rate (quantile units / 1M inserts).
  for rate in 0 0.01 0.1 0.5 2; do
    run "$idx" "drift_r$rate" --pattern drift --drift-from 0.1 --drift-rate "$rate"
  done
  # Regime change halfway through: to a narrow band, and to appends past the max.
  run "$idx" regime_band --pattern regime --regime-center 0.1
  run "$idx" regime_append --pattern regime --regime-append 1
done
echo "results appended to $SUM and $SER"
