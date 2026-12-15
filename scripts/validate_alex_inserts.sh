#!/usr/bin/env bash
# Validates this ALEX's write path against the authors' reference
# implementation: both are bulk loaded with the same keys, then run the same
# write-heavy workload, and their structure and adaptation counters are
# compared. Needs scripts/fetch_alex_reference.sh first; x86 only.
#
# Unlike scripts/validate_alex.sh, this does NOT demand an exact match, and a
# mismatch is not a bug on its own. Bulk loading is deterministic given the
# same arithmetic, so structure can be compared bit-for-bit. Inserts are not:
# both implementations decide where to split from floating-point boundary
# values, and this reimplementation deliberately differs in three places
# (documented in include/alex.h):
#   - it partitions a splitting node by the parent's own routing function
#     rather than by a value boundary with an off-by-one correction pass;
#   - on root expansion it rebuilds the outermost data node from the keys it
#     keeps, rather than erasing the moved range in place;
#   - it refits a child's model on the keys it actually receives instead of
#     reusing the parent's scaled model.
# So the pass criterion is: both implementations run the same workload, ours
# with zero errors; data and model node counts stay within TOL of each other;
# and ours is not more than TOL larger in index size or split count (a generous
# tripwire for a structural blow-up, not a claim of equivalence). Two reference
# behaviours are reported rather than failed, with the evidence next to the
# code below: its lookup errors on one append run, and its index growing far
# past ours under appends. The per-run table is there to be read, not just to
# go green.
#
# One counter is not comparable by construction: the reference only adds a
# data node's automatic expansions into num_expand_and_scales when that node
# later fails and gets restructured, so its "expand_and_scales" undercounts
# real expansions. Ours ("expansions") counts every one. The table prints
# both without comparing them.
set -euo pipefail
cd "$(dirname "$0")/.."
make -s reference
OUT=$(mktemp)
LOG=$(mktemp)
trap 'rm -f "$OUT" "$LOG"' EXIT
# Any failed run aborts with its error message (set -e), never silently.
bench_ref() {
  ./build/bench_ref "$@" >> "$LOG" 2>&1 || { echo "FAILED: bench_ref $*" >&2; { grep "^error:" "$LOG" | tail -1 || tail -3 "$LOG"; } >&2; exit 1; }
}
# The reference run is allowed one failure mode: exit status 1, which the bench
# uses for lookup misses / failed inserts / verify failures after the run
# completed and its CSV row was written. The reference has a real routing bug
# that produces exactly that (synthetic:sequential, append, 64 KB nodes, seed 1:
# bulk-loaded key 200000 is stored in the leaf starting at 200000, but its
# parent routes it to the previous leaf, so it is unreachable from the start).
# Those errors are reported in the table below as a reference defect. Any other
# failure (an exception, exit 2; a crash) still aborts. Ours gets no such slack.
bench_reference() {
  local rc=0
  ./build/bench_ref "$@" >> "$LOG" 2>&1 || rc=$?
  if [[ $rc -ne 0 && $rc -ne 1 ]]; then
    echo "FAILED (exit $rc): bench_ref $*" >&2
    { grep "^error:" "$LOG" | tail -1 || tail -3 "$LOG"; } >&2
    exit 1
  fi
}

if [[ -n ${DATASETS:-} ]]; then
  read -r -a datasets <<< "$DATASETS"
else
  datasets=(synthetic:lognormal synthetic:normal synthetic:uniform synthetic:sequential)
  for f in data/*_uint32 data/*_uint64; do [[ -f $f ]] && datasets+=("$f"); done
fi
SIZES=${SIZES:-"200000 2000000"}
NODE_BYTES=${NODE_BYTES:-"16777216 65536"}
TOL=${TOL:-3.0}

# Patterns: the paper's own write mixes, plus the three drift workloads that
# weeks 9-10 plot. Each entry is a label and the extra bench flags it needs.
patterns=(
  "writeheavy|--mix writeheavy"
  "writeonly|--mix writeonly"
  "hotrange|--pattern hotrange --hot-width 0.01 --insert-frac 0.5"
  "drift|--pattern drift --drift-from 0.1 --drift-rate 0.5 --insert-frac 0.5"
  "append|--pattern regime --regime-append 1 --insert-frac 0.5"
)

for ds in "${datasets[@]}"; do
  for n in $SIZES; do
    init=$((n / 2))
    ops=$((n / 2))
    for nb in $NODE_BYTES; do
      for p in "${patterns[@]}"; do
        pat=${p%%|*}
        read -r -a extra <<< "${p#*|}"
        run=(--dataset "$ds" --n "$n" --init "$init" --ops "$ops" "${extra[@]}"
             --alex-max-node-bytes "$nb" --seed 1 --csv "$OUT")
        key="$(basename "$ds")|$n|$nb|$pat"
        bench_reference --index alexref "${run[@]}" --label "$key|ref"
        bench_ref --index alex "${run[@]}" --label "$key|ours"
      done
    done
  done
done

python3 - "$OUT" "$TOL" <<'PY'
import csv, sys
from collections import defaultdict

tol = float(sys.argv[2])
runs = defaultdict(dict)
for r in csv.DictReader(open(sys.argv[1])):
    ds, n, nb, pat, mode = r["label"].split("|")
    c = dict(kv.split("=") for kv in r["counters"].split(";") if kv)
    runs[(ds, int(n), int(nb), pat)][mode] = (r, c)

def ratio(a, b):
    if a == b:
        return 1.0
    return float(max(a, b)) / max(1.0, float(min(a, b)))

hdr = (f"{'dataset':20}{'n':>9}{'node B':>9}{'pattern':>12}  "
       f"{'data nodes ref|ours':>21}{'model ref|ours':>16}"
       f"{'splits ref|ours':>18}{'index MB ref|ours':>20}  ok")
print(hdr)
print("-" * len(hdr))

fails = []
ref_bugs = []
ref_bloat = []
for key in sorted(runs):
    r = runs[key]
    if "ref" not in r or "ours" not in r:
        fails.append(f"{key}: missing a run")
        continue
    (rr, rc), (orow, oc) = r["ref"], r["ours"]

    # The reference counts the empty root data node its constructor makes.
    ref_data = int(rc["data_nodes"]) - 1
    our_data = int(oc["data_nodes"])
    ref_model = int(rc["model_nodes"])
    our_model = int(oc["model_nodes"])
    ref_splits = int(rc["downward_splits"]) + int(rc["sideways_splits"])
    our_splits = int(oc["downward_splits"]) + int(oc["sideways_splits"])
    ref_mb = int(rr["index_bytes"]) / 1e6
    our_mb = int(orow["index_bytes"]) / 1e6

    problems = []
    # Ours must be exact. Reference errors are its own bugs: reported, not fatal.
    if int(orow["errors"]):
        problems.append(f"errors ours={orow['errors']} (ref={rr['errors']})")
    if int(rr["errors"]):
        ref_bugs.append(f"{'|'.join(map(str, key))}: reference had {rr['errors']} "
                        f"lookup/verify error(s); ours had {orow['errors']}")
    # Both must end up holding the same number of keys.
    if rr["inserts"] != orow["inserts"] or rr["init_keys"] != orow["init_keys"]:
        problems.append("different workloads")
    # Node counts are checked both ways: an implementation that stopped
    # splitting would show up as far fewer data nodes than the reference.
    for name, a, b in (("data nodes", ref_data, our_data),
                       ("model nodes", ref_model, our_model)):
        if ratio(a, b) > tol:
            problems.append(f"{name} {a} vs {b}")
    # Index size and split counts are a tripwire for *our* blow-ups, so only
    # ours being larger fails. The reference being larger is its own known
    # behaviour: under appends its one-sided splits leave every key on one side
    # and it keeps splitting the same node, doubling the parent's pointer array
    # to the fanout limit (2^21 pointers, 16 MB at 16 MB nodes), then splitting
    # downward and doing it again. Ours splits the fuller half again instead
    # (README, "Lopsided splits"). Reported, not fatal.
    blowups = []
    for name, a, b in (("splits", ref_splits, our_splits),
                       ("index bytes", int(rr["index_bytes"]), int(orow["index_bytes"]))):
        if ratio(a, b) > tol:
            (problems if b > a else blowups).append(f"{name} {a} vs {b}")
    if blowups:
        ref_bloat.append(f"{'|'.join(map(str, key))}: ref vs ours " + "; ".join(blowups))

    ok = not problems
    if not ok:
        fails.append(f"{'|'.join(map(str, key))}: " + "; ".join(problems))
    print(f"{key[0]:20}{key[1]:>9}{key[2]:>9}{key[3]:>12}  "
          f"{f'{ref_data}|{our_data}':>21}{f'{ref_model}|{our_model}':>16}"
          f"{f'{ref_splits}|{our_splits}':>18}{f'{ref_mb:.2f}|{our_mb:.2f}':>20}  "
          f"{'yes' if ok else 'NO'}{' (ref errors)' if int(rr['errors']) else ''}"
          f"{' (ref larger)' if blowups else ''}")

if ref_bugs:
    print("\nreference ALEX correctness errors (its bugs, not ours; see the "
          "comment at bench_reference in this script):")
    for b in ref_bugs:
        print("  " + b)
if ref_bloat:
    print(f"\nreference ALEX more than {tol}x larger than ours (its lopsided-split "
          "growth; see the comment above the index-bytes check):")
    for b in ref_bloat:
        print("  " + b)

print("\nexpansions (not comparable: the reference only harvests a node's "
      "expansions when it later restructures)")
for key in sorted(runs):
    r = runs[key]
    if "ref" not in r or "ours" not in r:
        continue
    print(f"  {'|'.join(map(str, key)):52} ref expand_and_scales="
          f"{r['ref'][1].get('expand_and_scales', '?'):>9}  ours expansions="
          f"{r['ours'][1].get('expansions', '?'):>9}  "
          f"retrains {r['ref'][1].get('expand_and_retrains', '?')}|"
          f"{r['ours'][1].get('expand_and_retrains', '?')}")

if fails:
    print(f"\n{len(fails)} configuration(s) outside tolerance {tol}x:")
    for f in fails:
        print("  " + f)
    sys.exit(1)
print(f"\nwrite path: same keys, no errors, and structure within {tol}x of the "
      f"reference in all {len(runs)} configurations")
PY
