#!/usr/bin/env bash
# Re-runs every real-trace experiment in dependency order into a fresh folder (default results/repro; the scripts
# resume from raw files already present, so never point OUT at a folder with old results), then compares every
# summary .txt with the committed one in results/real.
# Needs the traces under data/ (see README, "Data") and the pinned versions in requirements.txt.
# Single core takes roughly 40 hours (phase 5, the final report, is about half); independent stages of a phase run in parallel with JOBS>1.
#   ./reproduce.sh            all phases
#   ./reproduce.sh 5          start at phase 5 (earlier outputs already in $OUT)
#   OUT=results/repro2 JOBS=2 ./reproduce.sh
set -euo pipefail
cd "$(dirname "$0")"
OUT=${OUT:-results/repro}
LOG=$OUT/logs
mkdir -p "$LOG" "$OUT/figures"
START=${1:-1}
JOBS=${JOBS:-1}

run() {  # run <name> <command...>, log to $LOG/<name>.log
  local name=$1; shift
  echo "[$(date +%H:%M)] $name"
  "$@" > "$LOG/$name.log" 2>&1 || { echo "FAILED: $name (see $LOG/$name.log)"; exit 1; }
}
par() {  # run a list of "name|command" jobs, JOBS at a time
  local pids=() spec
  for spec in "$@"; do
    run "${spec%%|*}" bash -c "${spec#*|}" &
    pids+=($!)
    if (( ${#pids[@]} >= JOBS )); then wait "${pids[0]}"; pids=("${pids[@]:1}"); fi
  done
  for p in "${pids[@]}"; do wait "$p"; done
}

if (( START <= 1 )); then  # 1. baselines on every source
  run baselines_msr python -u scripts/real_baselines.py --dir data/msr --out $OUT
  for t in cp ali meta; do
    run baselines_$t python -u scripts/real_baselines.py --dir data/$t --pattern '*.zst' --tag $t --out $OUT
  done
fi
if (( START <= 2 )); then  # 2. Progress Report 1: shift detector, gate, selection
  run real_experiment python -u scripts/real_experiment.py --dir data/msr --out $OUT --side 500000 \
      --natural-n 1500000 --train-pairs 10 --test-pairs 12 --skip-always
  run gate_tuning python -u scripts/real_gate_tuning.py --dir data/msr --out $OUT
  run controlled_shifts python -u scripts/real_controlled_shifts.py --dir data/msr --out $OUT
  run headroom_5 python -u scripts/policy_selection_headroom.py --out $OUT
  run learned_selector python -u scripts/learned_selector.py --out $OUT
  run hybrid_selector python -u scripts/hybrid_selector.py --out $OUT
  run always_overhead python -u scripts/real_always_overhead.py --dir data/msr --out $OUT
  run controlled_combos python -u scripts/real_controlled_combos.py --dir data/msr --out $OUT
  run headroom_sizes python -u scripts/policy_selection_headroom.py --sizes --out $OUT --tmp /tmp/hb
  par "headroom_1|python -u scripts/policy_selection_headroom.py --fraction 0.01 --out $OUT --tmp /tmp/h01" \
      "headroom_10|python -u scripts/policy_selection_headroom.py --fraction 0.10 --out $OUT --tmp /tmp/h10"
  run loso python -u scripts/loso_eval.py --out $OUT
fi
if (( START <= 3 )); then  # 3. switching, tuning and switchers at 1, 5 and 10%
  par "switching_1|python -u scripts/switching.py --fraction 0.01 --out $OUT" \
      "switching_5|python -u scripts/switching.py --fraction 0.05 --out $OUT" \
      "switching_10|python -u scripts/switching.py --fraction 0.10 --out $OUT"
  par "tuning_1|python -u scripts/s3fifo_tuning.py --fraction 0.01 --out $OUT" \
      "tuning_5|python -u scripts/s3fifo_tuning.py --fraction 0.05 --out $OUT" \
      "tuning_10|python -u scripts/s3fifo_tuning.py --fraction 0.10 --out $OUT"
  run cost_aware python -u scripts/cost_aware_switcher.py --out $OUT
fi
if (( START <= 4 )); then  # 4. Progress Report 2: sampled shadows, overhead, rules, sensitivity
  par "switcher_v2_1|python -u scripts/switcher_v2.py --fraction 0.01 --out $OUT --tmp /tmp/sw2_1" \
      "switcher_v2_5|python -u scripts/switcher_v2.py --fraction 0.05 --out $OUT --tmp /tmp/sw2_5" \
      "switcher_v2_10|python -u scripts/switcher_v2.py --fraction 0.10 --out $OUT --tmp /tmp/sw2_10"
  run shadow_overhead python -u scripts/shadow_overhead.py --out $OUT
  par "margin_1|python -u scripts/margin_switcher.py --fraction 0.01 --out $OUT" \
      "margin_5|python -u scripts/margin_switcher.py --fraction 0.05 --out $OUT" \
      "margin_10|python -u scripts/margin_switcher.py --fraction 0.10 --out $OUT"
  run gate_pr2 python -u scripts/gate_switcher.py --rates '' --out $OUT
  run workload python scripts/workload_analysis.py --out $OUT
fi
if (( START <= 5 )); then  # 5. Final report: randomized policies averaged, every rule re-run on corrected rates
  par "seeds_1|python -u scripts/seed_average.py --fraction 0.01 --out $OUT --tmp /tmp/seeds" \
      "seeds_5|python -u scripts/seed_average.py --fraction 0.05 --out $OUT --tmp /tmp/seeds" \
      "seeds_10|python -u scripts/seed_average.py --fraction 0.1 --out $OUT --tmp /tmp/seeds"
  run fix_rates python scripts/fix_random_rates.py --out $OUT --tmp /tmp/seeds
  par "reactive_1|python -u scripts/rerun_reactive.py --fraction 0.01 --out $OUT" \
      "reactive_5|python -u scripts/rerun_reactive.py --fraction 0.05 --out $OUT" \
      "reactive_10|python -u scripts/rerun_reactive.py --fraction 0.1 --out $OUT"
  par "v2avg_1|python -u scripts/switcher_v2.py --fraction 0.01 --rates _avg --out $OUT --tmp /tmp/sw2_1" \
      "v2avg_5|python -u scripts/switcher_v2.py --fraction 0.05 --rates _avg --out $OUT --tmp /tmp/sw2_5" \
      "v2avg_10|python -u scripts/switcher_v2.py --fraction 0.10 --rates _avg --out $OUT --tmp /tmp/sw2_10"
  par "marginavg_1|python -u scripts/margin_switcher.py --fraction 0.01 --rates _avg --out $OUT" \
      "marginavg_5|python -u scripts/margin_switcher.py --fraction 0.05 --rates _avg --out $OUT" \
      "marginavg_10|python -u scripts/margin_switcher.py --fraction 0.1 --rates _avg --out $OUT"
  par "avgplans_1|python -u scripts/average_plans.py --fraction 0.01 --out $OUT" \
      "avgplans_5|python -u scripts/average_plans.py --fraction 0.05 --out $OUT" \
      "avgplans_10|python -u scripts/average_plans.py --fraction 0.1 --out $OUT"
  run gate python -u scripts/gate_switcher.py --out $OUT
  par "window_1|python -u scripts/window_sensitivity.py --fraction 0.01 --out $OUT --tmp /tmp/ws" \
      "window_10|python -u scripts/window_sensitivity.py --fraction 0.10 --out $OUT --tmp /tmp/ws" \
      "size_1|python -u scripts/size_aware.py --fraction 0.01 --out $OUT --tmp /tmp/size" \
      "size_10|python -u scripts/size_aware.py --fraction 0.10 --out $OUT --tmp /tmp/size"
  run persistence python scripts/winner_persistence.py --out $OUT
  run source_breakdown python scripts/source_breakdown.py --out $OUT
  run onehit python scripts/fig_onehit.py --out $OUT --fig $OUT/figures/fig8_onehit_by_size.png
  run info_value python -u scripts/info_value.py --out $OUT
  for r in 0.01 0.05; do
    par "sampled_${r}_1|python -u scripts/sampled_rules.py --fraction 0.01 --rate $r --out $OUT" \
        "sampled_${r}_5|python -u scripts/sampled_rules.py --fraction 0.05 --rate $r --out $OUT" \
        "sampled_${r}_10|python -u scripts/sampled_rules.py --fraction 0.1 --rate $r --out $OUT"
  done
  par "sampledk6_1|python -u scripts/sampled_rules.py --fraction 0.01 --rate 0.05 --k 6 --out $OUT" \
      "sampledk6_5|python -u scripts/sampled_rules.py --fraction 0.05 --rate 0.05 --k 6 --out $OUT" \
      "sampledk6_10|python -u scripts/sampled_rules.py --fraction 0.1 --rate 0.05 --k 6 --out $OUT"
  run overhead17 python scripts/shadow_overhead17.py --out $OUT
  run stats python scripts/stats_tests.py --out $OUT
  # added in the last week: classifier on 5% shadows, hidden costs, byte-hit-rate decisions, longer traces
  run gate_shadow5 python -u scripts/gate_switcher.py --shadow 0.05 --out $OUT
  run stats_extra python scripts/stats_extra.py --out $OUT
  run hidden_costs python -u scripts/hidden_costs.py --out $OUT
  par "bytes_1|python -u scripts/size_aware.py --fraction 0.01 --target bytes --out $OUT --tmp /tmp/size" \
      "bytes_10|python -u scripts/size_aware.py --fraction 0.1 --target bytes --out $OUT --tmp /tmp/size"
  run trace_lengths python scripts/trace_lengths.py --out $OUT
  run longer python -u scripts/longer_traces.py --out $OUT --tmp /tmp/longer
  for r in 0 0.05; do
    par "history_${r}_1|python -u scripts/history_rules.py --fraction 0.01 --rate $r --out $OUT" \
        "history_${r}_5|python -u scripts/history_rules.py --fraction 0.05 --rate $r --out $OUT" \
        "history_${r}_10|python -u scripts/history_rules.py --fraction 0.1 --rate $r --out $OUT"
  done
  run failure python scripts/failure_analysis.py --out $OUT
  for f in 0.01 0.05 0.1; do run online_$f python -u scripts/online_controller.py --fraction $f --out $OUT; done
  run spread python -u scripts/random_spread.py --runs 20 --out $OUT
  for r in 0 0.05; do for f in 0.01 0.05 0.1; do run backoff_${f}_$r python -u scripts/backoff_rule.py --fraction $f --rate $r --out $OUT; done; done
  run costpred python -u scripts/switch_cost_predictor.py --out $OUT
  run persist_screen python scripts/persistence_rule.py --out $OUT
  for w in 250000 125000; do run short_$w python -u scripts/longer_traces.py --requests 3000000 --window $w --tag _3M_w$((w/1000))k --tmp /tmp/short$w --out $OUT; done
  run phase python scripts/phase_analysis.py --out $OUT
  run longer_tests python scripts/longer_tests.py --out $OUT
  run break_even python scripts/break_even.py --out $OUT
  run fig_break_even python scripts/fig_break_even.py --out $OUT
  if [[ -d data/cp_extra ]]; then  # learning curve and replication need the 40 extra CloudPhysics traces
    par "cpx_1|python -u scripts/cp_extra_rates.py --data data/cp_extra --fraction 0.01 --out $OUT" \
        "cpx_5|python -u scripts/cp_extra_rates.py --data data/cp_extra --fraction 0.05 --out $OUT" \
        "cpx_10|python -u scripts/cp_extra_rates.py --data data/cp_extra --fraction 0.1 --out $OUT"
    par "lc_1|python -u scripts/learning_curve.py --fraction 0.01 --out $OUT" \
        "lc_5|python -u scripts/learning_curve.py --fraction 0.05 --out $OUT" \
        "lc_10|python -u scripts/learning_curve.py --fraction 0.1 --out $OUT"
    run lc_figure python scripts/fig_learning_curve.py --out $OUT --fig $OUT/figures/fig9_learning_curve.png
    par "repl_1|python -u scripts/replication.py --fraction 0.01 --data data/cp_extra --out $OUT" \
        "repl_5|python -u scripts/replication.py --fraction 0.05 --data data/cp_extra --out $OUT" \
        "repl_10|python -u scripts/replication.py --fraction 0.1 --data data/cp_extra --out $OUT"
  else
    echo "data/cp_extra missing: skipping the learning curve and the replication"
  fi
  run demo python -u scripts/demo.py --out $OUT --video $OUT/demo/demo.mp4 --tmp /tmp/demo
  run final_figures python scripts/fig_final.py --out $OUT --demo-tmp /tmp/demo
fi
run figures python scripts/make_figures.py --out $OUT/figures

echo
echo "Summaries that differ from results/real (CACHEUS, LHD and LeCaR are randomized in libCacheSim and can move"
echo "results that use them, and the shadow_overhead timings depend on the machine; everything else should match):"
for f in results/real/*.txt; do
  g=$OUT/$(basename "$f")
  if [[ ! -f $g ]]; then echo "  missing  $(basename "$f")"; elif ! cmp -s "$f" "$g"; then echo "  differs  $(basename "$f")"; fi
done
python scripts/adaptive_window.py --out results/real
python scripts/adaptive_s3fifo_eval.py --phase tune --wider --out results/real
python scripts/adaptive_s3fifo_eval.py --phase test --wider --out results/real
python scripts/adaptive_s3fifo_eval.py --phase tune --wide --compat 7 --out results/real
python scripts/adaptive_s3fifo_eval.py --phase test --wide --compat 7 --out results/real
python scripts/standalone_and_check.py
python scripts/adaptive_s3fifo_eval.py --phase tune --climb --compat 7 --out results/real
python scripts/adaptive_s3fifo_eval.py --phase test --climb --compat 7 --out results/real
python scripts/climb_cost.py
python scripts/switching_window.py
python scripts/adaptive_s3fifo_eval.py --phase test --wide --compat 7 --on beyond --out results/real
python scripts/adaptive_s3fifo_eval.py --phase test --wide --compat 7 --on cp_extra --out results/real
S3_COMPAT=7 python scripts/adaptive_window.py --out results/lcs
python scripts/early_persistence.py
python -u scripts/wtinylfu_eval.py --shard 0/2
python -u scripts/wtinylfu_eval.py --shard 1/2
python scripts/wtinylfu_eval.py --summary
python scripts/fetch_study_traces.py
python scripts/persistence_prediction.py
python scripts/gated_hybrid.py
python -u scripts/bytes_eval.py --set beyond --shard 0/2
python -u scripts/bytes_eval.py --set beyond --shard 1/2
python scripts/bytes_eval.py --summary --set beyond
python -u scripts/bytes_eval.py --set new --shard 0/2
python -u scripts/bytes_eval.py --set new --shard 1/2
python scripts/bytes_eval.py --summary --set new
python -u scripts/blockcache_eval.py --backing /home/claude/backing.bin --nreq 12000000
python -u scripts/blockcache_eval.py --backing /home/claude/backing.bin --nreq 3000000
python -u scripts/blockcache_mt_eval.py --backing /home/claude/backing.bin
python -u scripts/twoq_eval.py --shard 0/2
python -u scripts/twoq_eval.py --shard 1/2
python scripts/twoq_eval.py --summary
python -u scripts/multifamily_eval.py --phase tune --shard 0/2
python -u scripts/multifamily_eval.py --phase tune --shard 1/2
python scripts/multifamily_eval.py --phase tune --summary
python -u scripts/multifamily_eval.py --phase test --shard 0/2
python -u scripts/multifamily_eval.py --phase test --shard 1/2
python scripts/multifamily_eval.py --phase test --summary
python scripts/persistence_bound.py
python -u scripts/admit_eval.py --shard 0/2
python -u scripts/admit_eval.py --shard 1/2
python scripts/admit_eval.py --summary
python scripts/fetch_more_traces.py --download
python -u scripts/bytes_eval.py --set more --shard 0/2
python -u scripts/bytes_eval.py --set more --shard 1/2
python scripts/bytes_eval.py --summary --set more
python -u scripts/cachelib_eval.py
python -u scripts/cachelib_eval.py --all
python -u scripts/cachelib_eval.py --rerun-small
python scripts/cachelib_eval.py --all --summary
python -u scripts/static_all_eval.py --family 2q
python -u scripts/static_all_eval.py --family wt
python scripts/persistence_bound_families.py
