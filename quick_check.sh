#!/usr/bin/env bash
# Quick check for graders: no traces needed, about 15 minutes on one core (most of it retraining the models of
# the value-of-information analysis).
# Copies the committed results/real to a scratch folder, re-runs every analysis step that works from the saved raw
# results (statistics, per-source breakdown, winner persistence, value of information, learning-curve and
# replication summaries, significance tests, figures), and diffs each regenerated summary against the committed one.
# The full re-run from the traces is reproduce.sh (about a day; needs the traces under data/, see README).
#   pip install -r requirements.txt && ./quick_check.sh
set -uo pipefail
cd "$(dirname "$0")"
OUT=$(mktemp -d)
cp -r results/real/. "$OUT"/
REGEN="winner_persistence_summary source_breakdown_summary onehit_by_size_summary info_value_summary stats_tests_summary
learning_curve_summary replication_summary sampled_rules_summary"
for p in $REGEN; do rm -f "$OUT"/$p*.txt; done   # the summaries this script rebuilds; upstream ones stay as inputs
mkdir -p "$OUT/figures"
fail=0
step() {  # step <name> <command...>
  local name=$1; shift
  if "$@" > "$OUT/$name.qc.log" 2>&1; then echo "ok      $name"; else echo "FAILED  $name (log: $OUT/$name.qc.log)"; fail=1; fi
}
step winner_persistence python scripts/winner_persistence.py --out "$OUT"
step source_breakdown   python scripts/source_breakdown.py --out "$OUT"
step onehit_figure      python scripts/fig_onehit.py --out "$OUT" --fig "$OUT/figures/fig8_onehit_by_size.png"
step value_of_info      python scripts/info_value.py --out "$OUT"
step stats_tests        python scripts/stats_tests.py --out "$OUT"
for f in 0.01 0.05 0.1; do
  step learning_curve_$f python scripts/learning_curve.py --fraction $f --out "$OUT"
  step replication_$f    python scripts/replication.py --fraction $f --out "$OUT"
  for r in 0.01 0.05; do step sampled_rules_${r}_$f python scripts/sampled_rules.py --fraction $f --rate $r --out "$OUT"; done
  step sampled_rules_k6_$f python scripts/sampled_rules.py --fraction $f --rate 0.05 --k 6 --out "$OUT"
done
step learning_figure    python scripts/fig_learning_curve.py --out "$OUT" --fig "$OUT/figures/fig9_learning_curve.png"
step strategies_figure  python scripts/fig_final.py --out "$OUT" --demo-tmp /nonexistent
echo "--- regenerated summaries vs committed (no output below means identical)"
n=0
for p in $REGEN; do
  for g in "$OUT"/$p*.txt; do
    [ -f "$g" ] || continue
    b=$(basename "$g"); n=$((n + 1))
    if [ ! -f "results/real/$b" ]; then echo "NEW     $b (not committed)"; fail=1
    elif ! diff -q "results/real/$b" "$g" > /dev/null; then echo "DIFFERS $b"; fail=1; fi
  done
done
echo "$n regenerated summaries compared with the committed ones"
echo "figures written to $OUT/figures"
exit $fail
