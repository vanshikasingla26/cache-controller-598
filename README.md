# cache-controller-598: shift-aware caching and policy selection on real block-storage traces

Can a cache react to workload shifts faster than an adaptive policy like ARC, and if not, where is the
real room to improve? This repository contains the simulator, detectors, learned components,
experiments and results. Unless noted, numbers are on real block-storage traces, in percentage points
of hit rate versus ARC, with 95% bootstrap confidence intervals over traces or volumes.

## Quick start (about 20 seconds, public data only)
```bash
pip install -r requirements.txt
python scripts/quickstart.py      # downloads a 2.7 MB real CloudPhysics sample, runs a miniature of each result
python -m pytest -q               # 38 tests
```

## Results at a glance
**Main result (final report).** On 38 real traces with six 500k-request windows, evaluated leave-one-source-out,
adapting per window helps at small caches and not at larger ones. Gains over default S3-FIFO in relative
miss-ratio reduction vs ARC, windows 2 to 6, mean [95% CI over traces]:

| strategy | 1% cache | 5% cache | 10% cache |
|---|---|---|---|
| *decisions from exact per-window hit rates* | | | |
| margin rule (switch only past a margin chosen on the training sources) | **+1.67 [+0.50, +3.49]** | -0.34 [-0.82, +0.10] | -0.57 [-1.46, +0.40] |
| switch-or-stay classifier, same cache size | +1.66 [+0.50, +3.47] | +0.02 | +0.26 |
| learned switcher | +0.03 | -0.42 | -0.95 |
| re-tune S3-FIFO per window | +0.67 [+0.23, +1.19] | -0.00 | -0.29 |
| *decisions from 1%-sampled shadows (`scripts/sampled_rules.py`)* | | | |
| margin rule | +0.97 [-0.07, +2.35] | -0.17 | -0.91 [-2.03, -0.06] |
| re-tune S3-FIFO per window | **+0.63 [+0.17, +1.18]** | -0.08 | -0.56 |
| learned switcher | +0.30 | -0.84 | -0.24 |
| *decisions from 5%-sampled shadows* | | | |
| margin rule | **+1.36 [+0.48, +2.57]** | -0.42 [-0.89, -0.03] | -0.82 |
| follow the winner | +1.34 [+0.48, +2.54] | +0.23 | -0.49 |
| re-tune S3-FIFO per window | +0.71 [+0.25, +1.24] | +0.04 | -0.30 |
| margin rule, 6 candidates only (`--k 6`) | +0.79 [+0.30, +1.40] | -0.48 | -0.06 |
| best candidate per window, no switching cost | +2.30 | +2.28 | +3.07 |

Half of the margin rule's 1% mean comes from one trace, msr:prxy_0, where W-TinyLFU beats S3-FIFO by 25
hit-rate points (without it: +0.90 [+0.37, +1.51] with exact rates, +0.43 [-0.23, +1.11] with sampled shadows;
median 0). With 5%-sampled shadows (measured, `scripts/shadow_overhead17.py`: 4.5x ARC's per-request work for all 17
candidates, 1.5x for six; 1% shadows cost 1.2x for 17) the margin rule keeps
most of the exact-rate gain (+0.89 [+0.35, +1.51] without msr:prxy_0). `scripts/stats_tests.py` runs paired
permutation and Wilcoxon tests with Holm's correction over all 36 rule x size comparisons (39): the classifier with exact rates passes every test (p=0.011); the exact-rate margin
rule passes the permutation and rank tests (p=0.028, 0.043) and is borderline without msr:prxy_0 (p=0.052); the
5%-shadow margin rule passes the permutation test (p=0.049) and is borderline on the others (p=0.09). At 5% and 10% nothing beats default S3-FIFO. The room grows with
cache size but is only captured at 1%, mostly on reuse-heavy traces (fig8). Adding 40 more CloudPhysics traces
to the learned switcher's training set removes most of its losses but does not make it beat the margin rule or
default S3-FIFO (fig9). Details are in the sections further down.

Earlier results:

1. **Policy selection, 42 real traces from 4 sources** (MSR-Cambridge 13, CloudPhysics 17, Alibaba 8, Meta 4;
   38 after excluding pure scans). Two folds, every trace is a test trace exactly once; hit rate on the
   second half of each trace (fig5):

   | selector | vs ARC | vs always S3-FIFO | positive vs ARC | cost per decision |
   |---|---|---|---|---|
   | always S3-FIFO | +0.35 [-0.09, +0.81] | - | 22/38 | none |
   | learned, cheap features only | +0.16 [-0.57, +0.72] | -0.19 [-1.19, +0.51] | 21/38 | 0.6 s |
   | miniature simulation, 1% sample (no ML) | +0.65 [+0.26, +1.08] | +0.30 [-0.02, +0.64] | 24/38 | 1.2 s |
   | miniature simulation, 5% sample (no ML) | +0.35 [-0.17, +0.81] | +0.00 [-0.75, +0.57] | 24/38 | 2.2 s |
   | **hybrid: 5% miniature simulation + learned model** | **+0.50 [+0.18, +0.84]** | +0.15 [-0.28, +0.56] | 21/38 | about 2.8 s |
   | full simulation of 9 policies on the first half | **+0.70 [+0.32, +1.13]** | **+0.35 [+0.03, +0.69]** | 24/38 | 11.1 s |
   | oracle: best policy per trace | +0.99 [+0.63, +1.40] | +0.64 [+0.35, +0.95] | 29/38 | - |

   Choosing the policy per trace beats ARC; only full simulation also beats always-S3-FIFO with a CI above
   zero. The learned hybrid beats ARC but not always-S3-FIFO or plain miniature simulation (hybrid minus
   1% miniature simulation: -0.16 [-0.55, +0.17]).
2. **Byte hit rate with real object sizes** (38 traces, two folds): always S3-FIFO +2.50 [+1.25, +3.93],
   picking from the first half +2.84 [+1.38, +4.48], oracle +3.30 [+1.87, +4.91]. Selection adds +0.33
   [-0.26, +0.90] over S3-FIFO, and nothing without the Meta traces (-0.09 [-0.62, +0.31]): with real sizes,
   switching from ARC to S3-FIFO captures most of the gain.
3. **Shift-aware controller on real MSR traces** (12 spliced pairs, 4 held-out volumes; fig2, fig3). With
   the true shift time: +2.6 points in the 50k accesses after the shift (+0.16 overall). With a real
   detector it loses to ARC: -0.84 overall (learned re-ranker), -1.68 (model-free), -0.81 with a gate tuned
   for hit rate; always-on re-ranking loses less (-0.30) and costs 95-260x ARC per access.
4. **Controlled shifts injected into real volumes** (single and combined dimensions; fig4): ARC is not
   further behind the clairvoyant optimum right after a shift than in steady state; an LRU-like action helps
   with mixed-in tenant traffic and hurts with scans; no adaptive policy (CACHEUS, S3-FIFO) is uniformly
   better than ARC right after a shift.
5. **Baselines** (fig1, `results/real/baselines_*.csv`): our ARC is bit-identical to libCacheSim's ARC on
   all 42 traces; no single policy wins everywhere.
6. **Synthetic servers** (one generator family, 8 held-out servers): the detector-gated learned re-ranker
   gains +2.50 points in transition windows; a model-free control gets +1.52 of that.

## Learned components: training, evaluation and checkpoints

We do not ship model checkpoints, because every model is small and is retrained inside the script that
evaluates it, in a few seconds to minutes. Training is deterministic: gradient-boosted trees use
`random_state=0`, ridge and logistic regression have no randomness, and the library versions are pinned in
`requirements.txt`. Rerunning a script therefore rebuilds the same models and the same numbers
(`./quick_check.sh` checks this against the committed summaries).

| Model | Trains and evaluates in | Training data |
|---|---|---|
| learned switcher (ridge or GBR per expert, Darwin-style) | `scripts/switcher_v2.py` | 3 training sources per fold (leave-one-source-out) |
| switch-or-stay classifier (logistic regression) | `scripts/gate_switcher.py` | same |
| margin rule (margin picked from {0, 0.5, 1, 2, 4, 8}) | `scripts/margin_switcher.py`, `scripts/sampled_rules.py` | same |
| learning curve (switcher + k extra CloudPhysics traces) | `scripts/learning_curve.py` | 21 non-CP traces + k of w60-w99 |
| value-of-information variants | `scripts/info_value.py` | same as the learned switcher |
| pre-registered replication | `scripts/replication.py` | 21 Alibaba, Meta and MSR traces; tested on w60-w99 |

Model definitions are in `scripts/learned_selector.py` (`make_models`). Switching costs used by the rules are
measured on the training traces of each fold by `scripts/switching.py` and `scripts/fix_random_rates.py`.

## Reproducing
```bash
pip install -r requirements.txt
```
**Data.** Download the `oracleGeneral` files from https://github.com/cacheMon/cache_dataset (rows
"Microsoft Cambridge", "CloudPhysics", "Alibaba Block", "MetaStorage", column "OracleGeneral format")
and place them as:
```
data/msr/msr_<volume>_oracleGeneral.zst      hm_0 prn_0 prn_1 proj_0 proj_1 proj_2 proj_4 prxy_0
                                             src1_0 src1_1 usr_1 usr_2 web_2
data/cp/w<id>.oracleGeneral.bin.zst          w18 w19 w32 w33 w36 w37 w40 w41 w42 w43 w100-w106
data/cp_extra/w<id>.oracleGeneral.bin.zst    w60-w99 (learning-curve training, replication test)
data/ali/alibabaBlock_<id>.oracleGeneral.zst 0 11 14 15 100 150 165 166
data/meta/block_traces_<i>.oracleGeneral.bin.zst  1-4
```
`python scripts/make_slice.py <file> <out.bin> --n 3000000` cuts a large trace down if needed.

**Quick check (no traces needed, about 15 minutes):** `./quick_check.sh` copies the committed `results/real` to
a scratch folder, re-runs every analysis step that works from the saved raw results (winner persistence, per-source
breakdown, value of information, sampled-shadow rules, learning-curve and replication summaries, significance
tests, figures) and diffs each regenerated summary against the committed one. On a fresh clone with
`requirements.txt` all 20 regenerated summaries are identical, and `python -m pytest tests` passes (38 tests).

**Reproduce everything:** `JOBS=2 ./reproduce.sh` runs every step below in order into `results/repro` and lists
any summary that differs from `results/real` (about 40 hours on one core; phase 5, the final report, is about
half, and `./reproduce.sh 5` starts there). The learning curve and the replication run only if `data/cp_extra`
is present. CACHEUS, LHD and LeCaR are randomized in libCacheSim, so results that use them can move slightly.

**Run** (single core; approximate times):
```bash
python -u scripts/real_baselines.py --dir data/msr --out results/real                     # ~15 min
for t in cp ali meta; do python -u scripts/real_baselines.py --dir data/$t --pattern '*.zst' --tag $t --out results/real; done  # ~35 min
python -u scripts/real_experiment.py --dir data/msr --out results/real --side 500000 \
       --natural-n 1500000 --train-pairs 10 --test-pairs 12 --skip-always                  # ~70 min
python -u scripts/real_gate_tuning.py --dir data/msr --out results/real                   # ~7 min
python -u scripts/real_controlled_shifts.py --dir data/msr --out results/real             # ~15 min
python -u scripts/policy_selection_headroom.py --out results/real                         # ~15 min
python -u scripts/learned_selector.py --out results/real                                  # ~15 min
python -u scripts/hybrid_selector.py --out results/real                                   # ~10 min
python -u scripts/real_always_overhead.py --dir data/msr --out results/real               # ~45 min
python -u scripts/real_controlled_combos.py --dir data/msr --out results/real             # ~20 min
python -u scripts/policy_selection_headroom.py --sizes --out results/real --tmp /tmp/hb   # ~20 min
python -u scripts/policy_selection_headroom.py --fraction 0.01 --out results/real --tmp /tmp/h01  # ~15 min
python -u scripts/policy_selection_headroom.py --fraction 0.10 --out results/real --tmp /tmp/h10  # ~15 min
python -u scripts/loso_eval.py --out results/real                                         # ~5 min
for f in 0.01 0.05 0.10; do
  python -u scripts/switching.py --fraction $f --out results/real                         # ~40 min each
  python -u scripts/s3fifo_tuning.py --fraction $f --out results/real                     # ~60 min each
done
python -u scripts/cost_aware_switcher.py --out results/real    # first switcher; superseded by switcher_v2.py
python -u scripts/shadow_overhead.py --out results/real                                   # ~5 min
python scripts/workload_analysis.py --out results/real                                    # seconds
# randomized policies (CACHEUS, LHD, LeCaR): 5 continuous runs each, then corrected rate files (*_avg_*)
for f in 0.01 0.05 0.1; do python -u scripts/seed_average.py --fraction $f --out results/real --tmp /tmp/seeds; done  # ~1 h each
python scripts/fix_random_rates.py --out results/real --tmp /tmp/seeds
for f in 0.01 0.05 0.1; do                     # everything below reads the corrected rates
  python -u scripts/rerun_reactive.py --fraction $f --out results/real                    # ~10 min each
  python -u scripts/switcher_v2.py --fraction $f --rates _avg --out results/real          # ~40 min each
  python -u scripts/margin_switcher.py --fraction $f --rates _avg --out results/real      # ~30 min each
done
for f in 0.01 0.1; do python -u scripts/window_sensitivity.py --fraction $f --out results/real --tmp /tmp/ws; done  # ~1 h each
python -u scripts/gate_switcher.py --out results/real                                     # ~40 min
for f in 0.01 0.05 0.1; do python -u scripts/size_aware.py --fraction $f --out results/real; done  # ~1 h each
python scripts/winner_persistence.py --out results/real && python scripts/source_breakdown.py --out results/real
python scripts/fig_onehit.py --out results/real
python -u scripts/info_value.py --out results/real                                       # ~10 min
for f in 0.01 0.05 0.1; do for r in 0.01 0.05; do python -u scripts/sampled_rules.py --fraction $f --rate $r --out results/real; done; done  # ~2 h
python -u scripts/sampled_rules.py --fraction 0.01 --rate 0.05 --k 6 --out results/real   # and 0.05, 0.1
python scripts/shadow_overhead17.py --out results/real
python scripts/stats_tests.py --out results/real
python -u scripts/gate_switcher.py --shadow 0.05 --out results/real && python scripts/stats_extra.py --out results/real  # ~1 h
python -u scripts/hidden_costs.py --out results/real                                     # ~5 min
for f in 0.01 0.1; do python -u scripts/size_aware.py --fraction $f --target bytes --out results/real; done  # ~1.5 h each
python scripts/trace_lengths.py --out results/real && python -u scripts/longer_traces.py --out results/real  # ~10 h with all four rules
for f in 0.01 0.05 0.1; do for r in 0 0.05; do python -u scripts/history_rules.py --fraction $f --rate $r --out results/real; done; done  # ~25 min
python scripts/failure_analysis.py --out results/real
for f in 0.01 0.05 0.1; do python -u scripts/online_controller.py --fraction $f --out results/real; done  # ~25 min each, ~4.5 GB RAM at 10%
python -u scripts/random_spread.py --runs 20 --out results/real                          # ~2 h
for f in 0.01 0.05 0.1; do for r in 0 0.05; do python -u scripts/backoff_rule.py --fraction $f --rate $r --out results/real; done; done
python -u scripts/switch_cost_predictor.py --out results/real                         # ~25 min
python scripts/persistence_rule.py --out results/real   # screen on rates; executed as rule persist in longer_traces.py
python scripts/longer_tests.py --out results/real
bash native/build.sh && bash native/build.sh master
python scripts/freeze_rules.py --out results/real    # already committed; rerunning gives the same file
python -u scripts/native_bench.py --out results/real   # ~1 h
python scripts/fetch_new_traces.py --download && python -u scripts/confirm_new_traces.py --traces 'data/new/*/*.zst' --no-exact --tag _new --out results/real
python -u scripts/confirm_new_traces.py --traces 'data/cp_extra/*.zst' --out results/real
python scripts/fetch_beyond_block.py --download
python -u scripts/native_rates.py --lib master --out results/real   # ~10 h
python -u scripts/confirm_new_traces.py --traces 'data/beyond/*/*.zst' --only default,ARC,margin_s5,persist_s5,model_s5 --bin native/controller_master --tag _beyond_libmaster --out results/real
python -u scripts/confirm_new_traces.py --traces 'data/new/*/*.zst' --only default,ARC,margin_s5,history_s5,persist_s5 --bin native/controller_master --tag _ablation_libmaster --out results/real
python -u scripts/adaptive_s3fifo_eval.py --phase tune --out results/real && python -u scripts/adaptive_s3fifo_eval.py --phase test --out results/real && python scripts/adaptive_vs_switching.py --out results/real && python -u scripts/hybrid_eval.py --out results/real
python -u scripts/adaptive_s3fifo_eval.py --phase tune --wide --out results/real && python -u scripts/adaptive_s3fifo_eval.py --phase test --wide --out results/real
for x in study new; do python -u scripts/s3fifo_static_grid.py --set $x --out results/real; done && python scripts/s3fifo_static_grid.py --summary --out results/real
python -u scripts/adaptive_s3fifo_eval.py --phase test --wide --on beyond --out results/real
for r in 0.01 0.1; do python -u scripts/adaptive_s3fifo_eval.py --phase test --wide --rate $r --out results/real; done && python scripts/adaptive_cost.py --out results/real
bash native/build.sh ml && python -u scripts/literature_baselines.py --out results/real && python -u scripts/literature_baselines.py --ml --sizes 0.05 --subset 8 --out results/real && python scripts/literature_baselines.py --summary --out results/real
python scripts/native_analysis.py --out results/real && python scripts/baselines.py --out results/real && python scripts/fig_headroom_persistence.py --out results/real
for o in '--rate 0.01 --tag _sens_rate0.01' '--rate 0.1 --tag _sens_rate0.1' '--cands ARC,LRU,LFU,WTinyLFU,Sieve --tag _sens_cands6' '--window 250000 --tag _sens_w250k' '--window 1000000 --tag _sens_w1m'; do python -u scripts/confirm_new_traces.py --traces 'data/new/*/*.zst' --only default,ARC,persist_s5,model_s5 --bin native/controller_master --out results/real $o; done
python -u scripts/confirm_new_traces.py --traces 'data/new/*/*.zst' --no-exact --bin native/controller_master --tag _new_libmaster --out results/real
python -u scripts/confirm_new_traces.py --traces 'data/ali/*.zst data/cp/*.zst data/msr/*.zst data/meta/*.zst' --bin native/controller_master --tag _libmaster --allow-trained --out results/real
for w in 250000 125000; do python -u scripts/longer_traces.py --requests 3000000 --window $w --tag _3M_w$((w/1000))k --tmp /tmp/short$w --out results/real; done
python scripts/phase_analysis.py --out results/real
python scripts/break_even.py --out results/real && python scripts/fig_break_even.py --out results/real
for f in 0.01 0.05 0.1; do python -u scripts/replication.py --fraction $f --data data/cp_extra --out results/real; done  # ~1.5 h
python scripts/fig_final.py --out results/real --demo-tmp /tmp/demo
# learning curve: 40 extra CloudPhysics traces (training only) in data/cp_extra
for f in 0.01 0.05 0.1; do python -u scripts/cp_extra_rates.py --data data/cp_extra --fraction $f --out results/real; done  # ~2 h each
for f in 0.01 0.05 0.1; do python -u scripts/learning_curve.py --fraction $f --out results/real; done  # ~30 min each
python scripts/fig_learning_curve.py --out results/real
python scripts/make_figures.py --out results/figures
python -u scripts/experiment.py && python -u scripts/lru_gate_control.py                  # synthetic
```
All scripts write their raw CSVs and summaries to `results/`; long runs save after every trace and
resume where they stopped.

## Baseline configuration
libCacheSim 0.3.5 Python bindings with default parameters for every policy: LRU, LFU, ARC, LeCaR, CACHEUS,
S3-FIFO, SIEVE, W-TinyLFU, LHD, and Belady (MIN, offline). Objects are unit size (`ignore_obj_size`), the
cache holds 5% of the unique objects of the trace slice (1% and 10% also reported), caches start cold, and
each trace is cut to its first N requests (3M unless stated). The controller experiments use this
repository's Python ARC / LRU / LFU / Belady; ARC is checked against libCacheSim on every trace.

## Class feedback on the Nov 5 presentation: overhead, cache size, workloads, scans
Four questions came back from the class: the switcher assumes all six experts run as full shadows in the
background, so what does that cost; does the result change with cache size; which workloads does adaptation
help; and do the conclusions depend on dropping the scan-heavy traces.

**Sampled shadows** (`scripts/switcher_v2.py`). The switcher's input is each expert's hit rate on the window
that just ended. Instead of full shadows we run each expert on a 1% or 5% hash sample of object IDs with the
cache scaled by the same rate (miniature simulation, SHARDS-style sampling), retrain on those estimates and
evaluate leave-one-source-out exactly as before. Labels stay exact. Cache 10%, windows 2-6, 38 traces:

| switcher input | vs ARC | minus default S3-FIFO | better / worse on | switches |
|---|---|---|---|---|
| default S3-FIFO | +1.91% [+0.80, +3.05] | n/a | n/a | 0 |
| exact shadows, last window | +1.50% [+0.17, +3.00] | -0.41% [-1.45, +0.54] | 10 / 9 | 1.29 |
| exact shadows, two windows of history | +1.05% [+0.02, +2.08] | -0.86% [-1.69, -0.16] | 7 / 17 | 1.76 |
| 1% sampled shadows, last window | +1.70% [+0.40, +3.16] | -0.21% [-1.03, +0.61] | 9 / 13 | 1.13 |
| 1% sampled shadows, two windows | +1.36% [+0.18, +2.60] | -0.55% [-1.30, +0.08] | 11 / 12 | 1.18 |
| 5% sampled shadows, last window | +1.22% [-0.08, +2.68] | -0.69% [-1.47, +0.09] | 6 / 20 | 1.42 |

1% samples pick the same winner among the six experts in 76% of windows (Spearman 0.84 with the exact hit
rates), 5% samples in 82% (0.90). Adding history hurts in both cases: with about 150 training rows per fold
the extra features add variance, not signal.

**Overhead** (`scripts/shadow_overhead.py`). Native libCacheSim time over 3M requests on three traces, with the
one-time cache allocation subtracted (libCacheSim allocates a large hash table per cache, which otherwise
dominates the sampled runs). Per-request work relative to running ARC alone: six full shadows 12.8x, six
shadows at 5% 1.48x, six shadows at 1% 0.25x. Sampling at 1% makes the controller's background work about
50 times cheaper with no loss in the decisions above. The learned part (six small GBR predictions per window
boundary) is negligible next to this.

**Switching at a 1% cache** (`scripts/switching.py --fraction 0.01`). Same mechanics as the section below.

| windows 2-6, cache 1% | vs ARC | positive |
|---|---|---|
| always S3-FIFO | +0.06% [-0.55, +0.63] | 25/38 |
| switch each window, carry | +1.03% [+0.14, +2.45] | 26/38 |
| switch each window, replay | +1.12% [+0.28, +2.25] | 26/38 |
| ceiling, no switching cost | +2.50% [+1.33, +4.43] | 38/38 |

Replay minus always S3-FIFO: +1.07% [+0.16, +2.21]. The measured cost per switch is about zero at 1% (carry
+0.10 points, replay -0.08), so even the naive rule wins at small caches. Together with 5% (tie) and 10%
(loss), switching cost grows with cache size and decides whether switching pays.

**Simple rules vs the learned switcher at 1%, 5% and 10%** (`s3fifo_tuning.py` and `switcher_v2.py` with
`--fraction`). Difference in relative miss-ratio reduction against default S3-FIFO, windows 2-6, 38 traces:

| minus default S3-FIFO | cache 1% | cache 5% | cache 10% |
|---|---|---|---|
| default S3-FIFO itself, vs ARC | +0.06% | +1.50% | +1.91% |
| re-tune S3-FIFO settings each window | **+0.67%** [+0.23, +1.19] | -0.00% [-0.78, +0.78] | -0.29% [-1.32, +0.78] |
| switch policies each window | +0.97% [-0.04, +2.42] | -0.40% [-1.32, +0.52] | -1.07% [-2.16, +0.00] |
| settings and policies, last window's best | **+1.00%** [+0.23, +2.00] | -0.27% [-1.16, +0.63] | -0.51% [-1.85, +0.89] |
| same, switch only past a margin chosen on training sources (`margin_switcher.py`) | **+1.23%** [+0.34, +2.44] | **-0.67%** [-1.26, -0.14] | -0.40% [-1.12, +0.27] |
| learned cost-aware, full shadows | -0.47% [-1.44, +0.37] | **-0.74%** [-1.42, -0.09] | -0.41% [-1.45, +0.54] |
| learned cost-aware, 1% shadows | -0.37% [-1.23, +0.35] | **-1.52%** [-2.74, -0.57] | -0.21% [-1.03, +0.61] |
| hindsight ceiling (17 candidates per window) | +2.66% | +3.47% | +4.20% |

At a 1% cache the simple reactive rules beat the default, best of all the margin rule (margin of 0 to 8 hit-rate points chosen per held-out source on the training sources, then executed exactly; it switches 0.6 times per trace at 10% but its margin flips between 0 and 8 across folds at 5%, where it loses); the learned switcher does not at any size, even
though its leave-one-trace-out score on the training sources is positive in every fold (+0.35 to +1.75
points with full shadows). It does not transfer to a held-out source. Two fixes came out of this run:
(1) at 5% the switching cost measured on the training traces was negative in all four folds (noise around
zero), which turned the cost rule into a bonus for switching (3.3 switches per trace, -1.03%); the cost is
now clamped at zero (2.1 switches, -0.74%). The unclamped run is kept as `switcher_v2_*_noclamp.*`.
(2) At a 1% cache a 1% sample leaves S3-FIFO with a cache of a few dozen objects, too small for its 2% small
queue, so the sampling rate is raised for those traces to keep each miniature cache at 50 objects or more;
the sampled winner matches the exact one in 59% of windows at 1% (76% at 10%).

**Switch-or-stay gate** (`scripts/gate_switcher.py`). Instead of six regressors, one logistic-regression
classifier decides whether moving to last window's winner pays off next window. Trained on the test cache size
only it gains +0.52% [+0.05, +1.06] at 1% and ties at 5% (+0.23%) and 10% (-0.29% [-0.64, -0.00]). Trained on
all three cache sizes pooled (3x the rows) it is worse at 1% and 5%; a margin chosen on pooled sizes is worse at
10%. The switching decision is specific to the cache size.

**Window length** (`scripts/window_sensitivity.py`). Simple rules with 250k, 500k and 1M-request windows over
the same 3M requests, difference from default S3-FIFO:

| | 1%: 250k | 1%: 500k | 1%: 1M | 10%: 250k | 10%: 500k | 10%: 1M |
|---|---|---|---|---|---|---|
| re-tune S3-FIFO | **+0.64%** | **+0.67%** | **+0.61%** | -0.94% | -0.29% | +0.14% |
| switch policies | **+0.65%** | **+1.24%** | +1.10% | **-1.62%** | -0.74% | -0.16% |
| settings and policies | **+0.86%** | **+1.06%** | +0.58% | **-1.84%** | -0.54% | +0.43% |
| with margin (LOSO) | **+0.89%** | **+1.06%** | **+0.64%** | **-1.70%** | -0.33% | +0.08% |

Bold: 95% interval excludes zero. The 1% win holds at every window length; at 10% nothing wins, and short windows
pay the switching cost more often. (The 500k column re-runs the plans and differs slightly from the tables above
because CACHEUS, LHD and LeCaR are randomized in libCacheSim: CACHEUS's per-window hit rate changes by up to 0.9
between identical runs on one trace. The other 14 candidates reproduce the native hit rates exactly.)

**When does adaptation pay off?** (`scripts/workload_analysis.py`). Spearman correlation over 38 traces between
window-mean workload statistics and the gain over always running S3-FIFO. The one-hit share is the strongest
signal: -0.54 against the per-window room at 10% and -0.26 against the gain the selector realizes at 5%;
accesses per object goes the other way (+0.47, +0.23). Split into thirds by one-hit share, the room at 10%
per window is +7.76% for the reuse-heavy third and about +2% for the other two, and the realized 5% gain
falls from +1.26% to +0.19%. Adaptation pays on workloads with reuse to exploit; on mostly one-hit traffic
every policy misses the same requests.

**Scan-exclusion sensitivity.** Our rule drops 4 of 42 MSR slices with more than 90% one-hit objects. Keeping
them changes no conclusion: picking from the first half minus always S3-FIFO is +1.30% vs +1.20% (all 42)
at 1%, +0.85% vs +0.80% at 5%, -0.47% vs -0.35% at 10%. On the four scan traces themselves every method is
within 0.8% of ARC, because ARC's hit rate there is close to zero.

## Cost-aware learned switcher (`scripts/cost_aware_switcher.py`)
The previous two sections say the room is there but "last window's best" is a bad rule. This switcher
predicts instead, and only moves when the predicted gain beats the measured switching cost. Leave-one-source-
out, cache 10%, same windows, carry mechanics and metric. Per held-out source and using only the other
three: a Darwin-style small set of K = 6 experts (default S3-FIFO plus the five candidates that most often
win a window on the training traces), one regressor per expert predicting its next-window gain over default
S3-FIFO from this window's expert gains plus the cheap workload features (model chosen by leave-one-trace-out
CV; gradient boosting won in every fold), and the switching cost measured on the training traces (0.19 to 1.11
points). Start from default S3-FIFO; move to the expert with the largest predicted gain over the current one
only if that gain exceeds the cost. The experts' hit rates on the last window are assumed known (shadow
simulation of 6 experts, the same information the naive rule uses).

| windows 2-6, relative miss-ratio reduction vs ARC | mean [95% CI over 38 traces] | vs default S3-FIFO | switches per trace |
|---|---|---|---|
| S3-FIFO default | +1.91% [+0.80, +3.01] | n/a | 0 |
| naive hybrid (last window's best, all 17 candidates) | +1.40% [+0.10, +3.07] | -0.51% [-1.83, +0.95] | about 3 |
| learned, no cost rule | +1.40% [+0.05, +2.90] | -0.51% [-1.53, +0.47] | 2.2 |
| learned, cost-aware | +1.59% [+0.28, +3.04] | -0.32% [-1.31, +0.63] | 1.3 |
| ceiling: best candidate per window, no cost | +6.11% [+3.80, +9.71] | n/a | n/a |

Learned cost-aware minus default by held-out source: Alibaba +0.00%, CloudPhysics -0.10%, Meta +0.00%,
MSR -1.16%; it beats the default on 10 of 38 traces. Leave-one-trace-out CV gains on the training sources
were small (+0.01 to +0.38 points).
**Reading:** the cost rule does what it should (fewer switches, smaller loss than switching freely), but the
model cannot predict next-window winners well enough to beat simply running S3-FIFO, so it mostly ends up
staying put. With about 150 training rows per fold this is a prediction problem, not a mechanics problem:
the ceiling over the default is +4.2%, and reaching any of it needs much better next-window prediction
(more training traces, or Darwin-style cross-expert prediction instead of shadow hit rates).

## Tuning S3-FIFO per window vs switching policies (`scripts/s3fifo_tuning.py`, fig7)
Feedback on Progress Report 1 suggested tuning the near-best policy's parameters per window instead of
switching among policies, or a mix of both. Same 38 traces, windows, causal rule ("best on the window that
just ended"), carry mechanics and metric as the switching section. Settings: S3-FIFO small-queue ratio in
{0.02, 0.1, 0.25, 0.5} x promotion threshold in {1, 2} (libCacheSim's default is 0.1 / 2).

| windows 2-6, cache 10%, relative miss-ratio reduction vs ARC | mean [95% CI] | vs default S3-FIFO |
|---|---|---|
| S3-FIFO default | +1.91% [+0.80, +3.05] | n/a |
| S3-FIFO tuned once (best setting on window 1, kept) | +1.76% [+0.39, +3.24] | -0.15% [-1.03, +0.76] |
| S3-FIFO re-tuned every window | +1.62% [+0.38, +3.05] | -0.29% [-1.32, +0.78] |
| policy switching | +0.84% [-0.26, +1.95] | -1.07% [-2.16, +0.00] |
| hybrid (policies and settings) | +1.40% [+0.05, +3.10] | -0.51% [-1.85, +0.89] |
| ceiling: best setting per window, no cost | +3.62% [+2.55, +4.87] | n/a |
| ceiling: best of everything per window, no cost | +6.11% [+3.77, +9.60] | n/a |

The setting that wins window 1 is spread across the grid (small-queue ratio 0.02 on 18 traces, 0.5 on 10,
the default 0.1/2 on 1), yet keeping it does no better than the default afterwards.
**Reading:** re-tuning within S3-FIFO loses much less than switching policies (-0.29% vs -1.07% against the
default), which supports the feedback's point that staying inside one policy avoids most of the switching
cost. But with a "last window's best" rule none of the adaptive strategies beats plain S3-FIFO, while the
ceilings (+1.7% from settings alone, +4.2% from everything, over the default) show there is room. The
missing piece is a selector that predicts the next window instead of echoing the last one, and that only
changes when the expected gain beats the measured cost.

## Policy switching with real mechanics and measured switching cost (`scripts/switching.py`)
Feedback on Progress Report 1 asked to define the switching mechanics and to measure the switching cost by
simulation. Each trace (first 3M requests, 38 traces, cache 10% of unique objects) is cut into six windows
of 500k requests. At each boundary the rule picks the policy with the best hit rate on the window that just
ended (causal, no learning) and switches if it differs. Two mechanics, fixed in advance: **carry** reads the
old policy's exact resident set (libCacheSim lookup without side effects) and inserts it into the new policy
oldest first, giving objects seen at least twice in the last window one extra uncounted access so
frequency-based policies treat them as hot; **replay** starts the new policy empty and replays the last
window uncounted. Switching cost of a switch into B = hit rate of B run continuously from the start minus
hit rate of the switched cache, in the window right after the switch.

| windows 2-6, relative miss-ratio reduction vs ARC | mean [95% CI over traces] | positive |
|---|---|---|
| always S3-FIFO | +1.91% [+0.80, +3.05] | 28/38 |
| switch each window, carry | +0.84% [-0.26, +1.95] | 23/38 |
| switch each window, replay | +0.49% [-0.77, +1.79] | 19/38 |
| best policy per window, no switching cost (ceiling) | +5.86% [+3.53, +9.35] | 38/38 |

Measured cost per switch: +0.80 hit-rate points [+0.27, +1.40] with carry, +0.96 [+0.45, +1.58] with
replay; 2.9 switches per trace on average. Carry minus always-S3-FIFO: -1.07% [-2.16, +0.00]; replay:
-1.42% [-2.64, -0.27].
Same experiment at cache 5% (38 traces): always S3-FIFO +1.50% [+0.50, +2.44], switch with carry +1.09%
[+0.25, +1.90], switch with replay +1.56% [+0.58, +2.56], ceiling +4.78% [+3.23, +6.97]; replay minus
always-S3-FIFO +0.06% [-1.00, +1.11]. Measured cost per switch is indistinguishable from zero at 5% (carry
+0.04 points [-1.33, +1.09], replay -0.42 [-2.19, +0.75]) but about 0.8-1.0 points at 10%: the larger the
cache, the more state a new policy has to rebuild, so switching gets more expensive as the cache grows.

**Reading:** switching has a real cost of about one hit-rate point in the window after each switch, and
choosing by last window's winner switches too often and too noisily, so it loses to always running
S3-FIFO. The ceiling (+5.9%) says the room is there; the selection rule is the bottleneck. A switcher has
to switch only when the predicted gain clearly beats the measured cost. Darwin (Chen et al., SIGCOMM 2023)
attacks the selection side for CDN admission settings: it clusters traffic features offline, keeps a small
set of expert configurations per cluster, and picks among them online with a neural bandit, using networks
that predict how experts it is not running would do. Our setting differs (eviction policies, block traces)
and our cost measurements give the threshold such a selector has to clear.

## Leave-one-source-out, relative miss-ratio reduction, by cache size (`scripts/loso_eval.py`, fig6)
Feedback on Progress Report 1 asked for leave-one-source-out (LOSO) as the main generalization test and
for effects as relative miss-ratio reduction, broken down by cache size. Here everything learned or chosen
(the best fixed policy, the learned selectors, their model choice) uses three trace sources and is tested
on the fourth; every one of the 38 traces is tested once. Metric: (miss ratio of ARC - miss ratio of the
selector) / miss ratio of ARC, on the second half of each trace, mean [95% CI over traces].

| selector | cache 1% | cache 5% | cache 10% |
|---|---|---|---|
| always S3-FIFO | -0.21% [-0.81, +0.39] | +0.74% [-0.01, +1.50] | +0.41% [-0.60, +1.54] |
| best fixed on the training sources | -1.35% [-2.02, -0.71] | +0.74% [-0.01, +1.50] | +0.41% [-0.60, +1.54] |
| learned, features only | n/a | -0.19% [-1.34, +0.79] | n/a |
| hybrid (5% mini-sim + learned) | n/a | +0.64% [-0.05, +1.34] | n/a |
| pick from first half (simulation) | +1.09% [-0.14, +2.89] | **+1.59% [+0.88, +2.33]** | -0.06% [-2.44, +1.57] |
| oracle per trace | +1.51% [+0.55, +3.17] | +2.08% [+1.44, +2.79] | +2.35% [+1.24, +3.95] |

Pick-from-first-half minus always-S3-FIFO: +1.30% [+0.15, +2.82] at 1%, +0.85% [+0.20, +1.53] at 5%,
-0.47% [-3.44, +1.35] at 10%. At 1% the "best fixed on training sources" is not S3-FIFO and loses to ARC
(see `results/real/loso_results.csv`). ARC's median miss ratio is 0.60 / 0.52 / 0.50 at 1 / 5 / 10%, so
a 0.70-point hit-rate gain at 5% is a 1.6% cut in misses. Per held-out source at 5%: always-S3-FIFO cuts
misses on Alibaba (+2.18%), CloudPhysics (+0.63%) and MSR (+1.15%) but makes Meta worse (-2.56%), where both
the simulation selector (+2.63%) and the learned hybrid (+2.69%) recover the full gain.

**Reading:** under the stricter LOSO split, choosing the policy from the first half beats both ARC and
always-S3-FIFO at small and medium caches. At 10% it does not: the room (oracle +2.35%) is largest there,
but the policy that wins the first half often does not win the second, which points at re-selecting over
time rather than once per trace. The learned hybrid matches the simulation selector on the held-out Meta
traces, where a single fixed policy fails, but does not beat always-S3-FIFO overall.

## Byte hit rate with real object sizes (`scripts/policy_selection_headroom.py --sizes`)
Same 38 traces, folds and protocol, but every request keeps its real size, the cache holds 5% of the unique
BYTES of the slice, and the metric is byte hit rate. W-TinyLFU is left out: libCacheSim sizes its count-min
sketch by the capacity in bytes and fails to allocate it.

| two folds, second half vs ARC (byte hit rate, points) | all 38 traces | without Meta (34) |
|---|---|---|
| always S3-FIFO (best fixed on TRAIN in both folds) | +2.50 [+1.25, +3.93], 29/38 | +1.65 [+0.65, +3.06], 25/34 |
| pick the policy that was best on the first half | +2.84 [+1.38, +4.48], 29/38 | +1.56 [+0.67, +2.90], 25/34 |
| oracle per trace | +3.30 [+1.87, +4.91], 33/38 | +2.08 [+1.13, +3.44], 29/34 |

Pick minus always-S3-FIFO: +0.33 [-0.26, +0.90] (all), -0.09 [-0.62, +0.31] (without Meta). Per dataset (pick
vs ARC): Meta +13.68, CloudPhysics +2.06, Alibaba +1.33, MSR +0.82; median over 38 traces +0.71.
**Reading:** with real sizes ARC (which ignores size) is clearly beaten, but simply using S3-FIFO captures
most of the gain; per-trace selection adds nothing significant.

## Switchers with real object sizes (`scripts/size_aware.py`, `results/real/size_aware_*`)
Same 38 traces, first 3M requests, six 500k windows, but every request keeps its real size and the cache holds
1% or 10% of the unique bytes. Sixteen candidates (W-TinyLFU left out, same reason as above). Strategies decide
on object hit rate and are executed with carry mechanics; the margin is chosen leave-one-source-out. Numbers are
strategy minus default S3-FIFO, in relative miss-ratio reduction vs ARC, windows 2-6, mean [95% CI over traces].

| | 1%, object | 1%, byte | 10%, object | 10%, byte |
|---|---|---|---|---|
| default S3-FIFO vs ARC | +6.69 [+4.54, +8.93] | +4.45 [+2.94, +6.11] | +6.78 [+4.38, +9.32] | +4.39 [+2.62, +6.31] |
| re-tune S3-FIFO | +0.37 [-0.05, +0.80] | +0.03 [-0.35, +0.43] | -0.57 [-1.63, +0.41] | -0.19 [-1.15, +0.76] |
| switch policies | +0.56 [-0.99, +2.13] | -3.45 [-5.73, -1.62] | +1.51 [-0.50, +3.58] | -8.14 [-12.07, -4.65] |
| settings and policies | +0.74 [-0.81, +2.25] | -3.19 [-5.51, -1.32] | +1.77 [+0.09, +3.55] | -7.08 [-10.83, -3.77] |
| with a margin | +0.85 [-0.67, +2.33] | -2.40 [-4.65, -0.68] | +1.27 [+0.04, +2.63] | -4.83 [-8.21, -2.15] |
| ceiling (per window, object) | +3.22 [+2.16, +4.49] | +0.95 [+0.60, +1.37] | +6.27 [+4.75, +7.98] | +2.74 [+1.96, +3.74] |

**Reading:** with real sizes the picture changes. Switching on object hit rate now helps the object miss ratio at
10% (the opposite of the unit-size result), but it costs a lot of byte miss ratio at both sizes. The reason is
LHD: it ranks objects by hits per byte, so it keeps small objects, wins most windows on object hit rate (the hybrid runs LHD in 101 of
190 windows at 1% and 108 at 10%) and gives up bytes. A switcher with sizes has to
pick its target metric explicitly; re-tuning S3-FIFO alone is neutral on both. Measured switching cost per
held-out source was 0.88 to 1.25 points at 1% and 1.10 to 1.78 at 10%.

## Learned cheap policy selector (`scripts/learned_selector.py`, `results/real/selector_*`)
Protocol fixed before results; same traces, folds and second-half hit rates as the policy-selection
section. Features = one pass over the last 500k requests (unique ratio, one-hit share, top-1%/10% access
share, sequential share, first-access share, inter-reference-gap histogram); no cache simulation. One
regressor per policy predicts its gain over ARC on the next window; the model (ridge or shallow gradient
boosting) is chosen per fold by leave-one-trace-out CV on that fold's TRAIN traces.

| second half vs ARC (points) | fold 0 (14 test traces) | both folds (38 test traces) |
|---|---|---|
| learned selector | +0.32 [+0.06, +0.62], 8/14 | +0.16 [-0.57, +0.72], 21/38 |
| always S3-FIFO | -0.01 [-0.45, +0.41], 9/14 | +0.35 [-0.09, +0.81], 22/38 |
| pick from first half (simulation) | +0.43 [+0.02, +0.83], 10/14 | +0.70 [+0.32, +1.13], 24/38 |
| oracle per trace | +0.62 [+0.36, +0.91], 11/14 | +0.99 [+0.63, +1.40], 29/38 |

Learned minus always-S3-FIFO over both folds: -0.19 [-1.19, +0.51]; same choice as the simulation on
18/38. CV on TRAIN: fold 0 ridge +0.00, GBR +0.45 (always-S3-FIFO +0.28); fold 1 ridge +0.40, GBR +0.40
(+0.13). The fold-0 result does not hold over both folds.
**Hidden costs.** Training (8 regressors): 1.2 s / 1.0 s per fold. Inference: 0.47 ms per decision. Feature
extraction: 0.58 s per 500k requests (Python) vs 11.1 s for simulating 9 policies on 1.5M requests natively
(about 19x; different languages and window lengths). State: one last-seen index per object seen so far,
median 0.74M entries at decision time (about 12 MB at 16 bytes per entry, at most 24 MB).

## Hybrid selector: miniature simulation + learned correction (`scripts/hybrid_selector.py`)
Miniature simulation (Waldspurger et al., ATC 2017): simulate the 9 policies on a hash-sampled R% of the
objects of the first half with the cache scaled by R, and pick the best. Hybrid: per policy, a regressor
predicts the next-window gain over ARC from the 5% miniature-simulation gains on the current window plus the
cheap features above; trained on TRAIN traces only (120 / 70 rows per fold), model chosen by leave-one-trace-
out CV (GBR in both folds; CV gains +0.39 / +0.42). Numbers are in "Results at a glance" item 1
(`results/real/hybrid_test_results.csv`). The 5% sample did worse than the 1% sample; both rates were fixed
in advance and are reported as measured. The hybrid beats ARC (+0.50 [+0.18, +0.84]) but does not beat
always-S3-FIFO or plain miniature simulation with a CI above zero.

## Policy selection across four real datasets (`scripts/policy_selection_headroom.py`, fig5)
Data: 42 real block traces, first 3M requests each: MSR-Cambridge 13, CloudPhysics 17, Alibaba 8, Meta 4
(`results/real/baselines_*.csv`). Our ARC equals libCacheSim's ARC on all 42 (max difference 6e-17).
Excluded by the fixed >90% one-hit rule: msr:proj_1, msr:proj_2, msr:src1_1, msr:usr_1; 38 remain.
Split fixed in advance: within each dataset traces are sorted by name and assigned to train/test
alternately (related neighbours cp w100-w106 and Alibaba 165/166 grouped); two folds swap the roles, so
every trace is tested once. Each trace is cut in two halves; all numbers are hit rate on the SECOND half,
cache = 5% of unique objects, libCacheSim native, 9 online policies.
Two folds (`results/real/policy_selection_2fold.csv`): pick-from-first-half +0.70 [+0.32, +1.13] (24/38),
oracle +0.99 [+0.63, +1.40]. The "best fixed policy on TRAIN" is S3-FIFO in fold 0 but ARC in fold 1, so
that baseline is reported as always-S3-FIFO in the tables (+0.35 [-0.09, +0.81]). Per dataset (pick vs ARC):
Alibaba +1.03, Meta +1.31, MSR +0.60, CloudPhysics +0.46.
**Reading:** choosing the policy per trace from its own recent history beats ARC on held-out traces from
four sources, and full simulation also beats always-S3-FIFO (+0.35 [+0.03, +0.69]). Selecting caches by
simulating candidate configurations is known (miniature simulations, Waldspurger et al., USENIX ATC 2017),
so the mechanism is not new; the contribution is the cross-dataset evaluation. One decision per trace, no
re-selection over time.

## Real MSR-Cambridge results (final for this run; see results/real/)
Data: 13 MSR-Cambridge volumes (libCacheSim `oracleGeneral` .zst). Unit-size objects, cache = 5% of
unique objects. Exclusion rule fixed before any result: volumes whose slice is more than 90% one-hit
objects (pure scans) are dropped from train and test (`src1_0`, `web_2`, `proj_1`, `proj_2`, `usr_1`),
leaving 4 train volumes (hm_0, prn_0, prn_1, src1_1) and 4 test volumes (proj_0, proj_4, prxy_0, usr_2),
split by server family. Detectors and the re-ranker are trained on TRAIN splices only.

1. **Baselines (3M requests per volume, `results/real/baselines_msr.csv`).** Our ARC equals libCacheSim's
   ARC on all 13 volumes (difference <= 7e-17). No policy wins everywhere (5% cache: S3-FIFO best on
   prn_1, W-TinyLFU on prn_0, ARC on proj_4). Six volumes are scan-dominated, hit rate < 7% for every policy.
2. **Spliced pairs with a known shift (12 pairs, 4 destination volumes).** Points of hit rate vs ARC:

   | gate | model | after shift | rest | overall |
   |---|---|---|---|---|
   | known shift | learned (GBT) | +2.64 | +0.03 | +0.16 [+0.05,+0.33] |
   | known shift | none (LRU-like) | +2.56 | -0.01 | +0.12 [+0.09,+0.16] |
   | detector | learned (GBT) | +1.21 | -0.95 | -0.84 [-1.27,-0.60] |
   | detector | none (LRU-like) | +1.89 | -1.87 | -1.68 [-2.58,-1.19] |
   | random, same lengths | learned (GBT) | +1.96 | -0.32 | -0.21 [-0.44,+0.02] |

   The detector-gated model beats ARC overall on only 4 of 12 pairs.
3. **Natural (unspliced) test volumes (4).** Overall vs ARC: LRU-like gate -1.74 [-3.91,-0.37],
   learned GBT gate -1.88 [-3.91,-0.43]; worse than ARC on all four volumes (proj_4: 0.143 -> 0.094).
4. **Detector on test splices.** Synthetic-tuned fixed: found 2 of 12 shifts, on for 79% of accesses.
   Real-tuned fixed: 1 of 12. Self-calibrating: 5 of 12, precision 0.11, on for 40%. Train F1 only 0.23-0.31.

**Reading:** the benefit exists when the controller knows the shift (about +2.6 points in the 50k
accesses after it, no loss elsewhere), and most of it comes from acting recency-like, not from the model
(+0.08 more). With a detector built from the reuse-gap statistic, the controller loses to ARC on real
traces. The detector is the bottleneck. On splices the model degrades more gently than the model-free
rule when the gate is wrong (-0.84 vs -1.68), but not on natural volumes (-1.88 vs -1.74, overlapping CIs).
The detector-chosen windows were worse places to act than random ones (steady -0.95 vs -0.32).

Caveats: shifts are artificial (a full swap between two real volumes); only 4 destination/test volumes,
so CIs are wide; the gate (fixed detector) was chosen by a rule set beforehand (higher TRAIN F1) even
though the self-calibrating one looks better on test; slices are the first 0.5M-3M requests of each volume.

## Hit-rate-tuned gate and the ceiling (`scripts/real_gate_tuning.py`, `results/real/gate_tuning_*`)
The F1-tuned detector lost to ARC, so the gate was re-tuned for hit rate on TRAIN only (14 traces,
174 configs) with a label-free proxy: gain = sum over gated accesses of (LRU hit - ARC hit) / n.
* **Ceiling of LRU-like switching.** Gating exactly the 1000-access windows where LRU beats ARC would
  gain only +0.74 (train), +0.74 (test splices), +0.68 (test natural) points overall. Always-LRU loses
  0.7 to 3.2 points.
* **Best tuned gate on TRAIN:** proxy +0.10 points, positive on only 36% of train traces.
* **Proxy validity:** correlation 0.98 with the real LRU-gated simulation on 32 TEST runs, mean absolute
  error 0.51 points (the real number is lower: switching eviction behavior costs hit rate).
* **Real LRU-gated ARC on TEST with the hit-rate-tuned gate:** splices -0.81 [-1.27,-0.56] (F1-tuned
  gate: -1.68), natural -1.49 [-3.23,-0.16] (F1-tuned gate: -1.74). Better, still worse than ARC.
So on these MSR traces, an "act like LRU around detected shifts" controller does not beat plain ARC even
with a gate tuned for hit rate; the best any such gate could do is below one point.

## Controlled one-dimension shifts on real volumes (`scripts/real_controlled_shifts.py`, fig4)
First 1M requests of each of the 8 usable MSR volumes; at request 500k ONE change with a controlled
magnitude: popularity (remap 25/50/100% of the post-shift hot set = blocks covering 50% of post-shift
accesses), scan (10/30/50% of requests become a sequential scan of new blocks), tenant (25/50% of
requests interleaved from another real volume). Gate = the hit-rate-tuned one (no tuning here).
Means over the 4 held-out test volumes:
* ARC's p takes 70k-230k accesses to half-swing, yet the MIN - ARC gap right after the shift is not
  larger than in steady state: transition-specific avoidable misses <= 0 in 6 of 8 scenarios (+98 and +44
  misses per 50k accesses in the other two). ARC's slow adaptation does not cause extra misses here.
* LRU-like action with the TRUE change point: -0.5 to -2.0 points after scans and partial hot-set swaps,
  +0.5 / +0.8 for tenant mixes, +0.1 for a full hot-set swap.
* The hit-rate-tuned detector found 1 of 32 test shifts (it is very conservative).
* MIN is 5-10 points above ARC in the 50k accesses after each shift: room exists, but it is not shift-specific.

## Always-on vs triggered re-ranker on real data, and its overhead (`scripts/real_always_overhead.py`)
Re-ranker (GBT) trained on TRAIN splices exactly as in `real_experiment.py` (1.56M rows, 11.8 s, 0.93 MB
model, saved as `results/real/models_real.pkl`); one TEST splice per held-out destination volume (4 pairs).

| variant (points vs ARC) | after the shift | overall | cost per access (Python) |
|---|---|---|---|
| ARC | 0 | 0 | 1.6 us |
| LRU-like, detector-triggered | +3.03 | -1.79 | 5.0 us |
| learned re-ranker, detector-triggered | +1.19 | -0.91 | 153 us |
| learned re-ranker, always on | +2.78 | -0.30 | 422 us |

On real data always-on loses less than detector-triggered, the opposite of the synthetic result: the gain
comes from the eviction choices, and the detector (about 5 false starts per trace, on 28% of the time) makes
it worse. Overhead: about 0.8 ms per model call, 0.33 calls per eviction when triggered and 0.97 always on,
i.e. 95-260x ARC's per-access cost in this implementation. A deployable version needs a much cheaper model.

## Combined shifts, and CACHEUS / S3-FIFO inside the shift window (`scripts/real_controlled_combos.py`)
Same setup as the single-dimension controlled shifts (first 1M requests, change at 500k, 4 held-out test
volumes; each dimension in its own id namespace). Points vs ARC, first 50k accesses after the shift / whole
trace:

| scenario | LRU-like, true change point | CACHEUS | S3-FIFO | MIN (after shift) |
|---|---|---|---|---|
| popularity 1.0 | +0.10 / +0.10 | +1.58 / +1.52 | +0.74 / +1.06 | +5.95 |
| scan 0.3 | -1.37 / -0.32 | -0.87 / +0.24 | -0.08 / +0.70 | +7.81 |
| tenant 0.5 | +0.78 / +0.04 | -0.67 / -0.55 | -2.05 / +0.17 | +7.54 |
| popularity + scan | -0.62 / -0.10 | -1.10 / +0.47 | -0.41 / +1.08 | +2.47 |
| popularity + tenant | +1.34 / +0.09 | -0.52 / -0.52 | -2.47 / +0.40 | +3.33 |
| scan + tenant | +1.52 / +0.13 | +0.40 / -1.39 | -1.26 / +0.45 | +5.65 |

An LRU-like action helps when tenant traffic is mixed in and hurts when a scan is involved. No adaptive
policy is uniformly better than ARC right after a shift: S3-FIFO wins overall in every scenario but loses up
to 2.5 points right after tenant-mixing shifts; CACHEUS wins after a popularity shift and loses on tenant mixes.
The detector found at most 1 of 4 shifts per scenario. Which policy is best depends on the kind of shift,
consistent with the policy-selection result. Not covered: request-rate changes (they do not change eviction
order in an object-count cache without time-based expiry) and object-size changes (see byte-level results).

## Final-report analyses: randomized policies, winner persistence, per-source transfer, one-hit share

**Randomized policies (`scripts/seed_average.py`, `scripts/fix_random_rates.py`).** CACHEUS, LHD and LeCaR are randomized in libCacheSim and the Python binding exposes no seed. `switching.py` and `s3fifo_tuning.py` compute per-window hit rates by simulating growing prefixes (500k, 1M, ... 3M requests) as separate runs and differencing the cumulative hits. That is exact for the deterministic candidates, but for the three randomized policies each prefix is an independent draw, so the difference amplifies run-to-run noise (14 of 2052 window rates fell outside [0, 1]). We re-ran each randomized policy 5 times as one continuous per-request run and averaged the per-window rates; `s3fifo_tuning_raw_avg_f{fr}.csv` holds the corrected rates. Within a continuous run, CACHEUS varies by about 0.7 to 1.0 hit-rate points per window between runs on average; LHD and LeCaR vary by at most about 0.13. With averaged rates the per-window ceiling over default S3-FIFO (relative miss-ratio reduction vs ARC, windows 2 to 6) is +2.30% [1.13, 4.10] at 1%, +2.28% [1.67, 2.94] at 5% and +3.07% [2.25, 4.03] at 10%, down from +2.67%, +3.47% and +4.21% with the differenced rates. Plan outcomes were always produced by simulating each plan, but the switchers chose their plans from the differenced rates, so we re-ran the margin rule and the learned switcher on the corrected rates (`--rates _avg`; outputs carry an `_avg` suffix, the original files are kept). Re-tuning S3-FIFO only uses the deterministic settings and does not change.

**Winner persistence (`scripts/winner_persistence.py`, corrected rates).** Among all 17 candidates, last window's winner is still the best in the next window 54%, 49% and 42% of the time at 1%, 5% and 10% caches, and within one hit-**Switchers re-run on corrected rates.** With clean inputs the measured switching cost is positive on every held-out source (0.3 to 0.9 points) and both switchers switch less. The margin rule improves at every size: +1.66% [0.50, 3.49] over default S3-FIFO at 1% (worse on 6 of 38 traces, previously +1.23% and 12), -0.34% [-0.81, +0.10] at 5% (previously -0.67%) and -0.57% [-1.46, +0.40] at 10% (previously -0.40%, within noise). The learned switcher with exact shadows moves from -0.47% to +0.03% at 1%, from -0.74% to -0.42% at 5% and from -0.41% to -0.95% at 10%; with 1% sampled shadows it is +0.30%, -0.84% and -0.24%.

**Per-source transfer (`scripts/source_breakdown.py`, re-run switchers).** At 1% the margin rule beats the learned switcher by +1.63% [0.39, 3.49]; at 5% and 10% the difference is within noise (+0.08% and +0.38%). The learned switcher's cross-validated score on the training sources overstates its held-out score most on CloudPhysics at 1% (+1.88 vs +0.04 points) and on MSR at 5% and 10% (gaps of 1.33 and 1.63 points). On Alibaba and Meta at 5% and 10% it never switches.

**One-hit share and cache size (`scripts/fig_onehit.py`, `results/real/figures/fig8_onehit_by_size.png`).** Traces are split into thirds by one-hit share. The room over default S3-FIFO is largest on the reuse-heavy third (+4.0%, +3.5% and +4.6% at 1%, 5% and 10%), but the margin rule only realizes gains at 1% (+3.3% on the reuse-heavy third, +1.5% on the middle third); at 5% and 10% it is near zero or negative.

reuse-heavy third (+4.0%, +3.5% and +4.6% at 1%, 5% and 10%), but the margin rule only realizes gains at 1% (+3.3% on the reuse-heavy third, +1.5% on the middle third).

**Learning curve with more CloudPhysics traces (`scripts/cp_extra_rates.py`, `scripts/learning_curve.py`, `results/real/figures/fig9_learning_curve.png`).** We added 40 CloudPhysics traces (w60 to w99, `data/cp_extra/`) that are only ever used for training. The test set stays the 17 CloudPhysics traces used everywhere else; the learned switcher (exact shadows, one window of history, unchanged otherwise) is trained on the 21 Alibaba, Meta and MSR traces plus k of the new traces, k = 0, 10, 20, 30, 40, with 5 random draws for k = 10 to 30. The switching cost is measured on the 21 non-CloudPhysics traces, so only the training data changes with k, and k = 0 reproduces the held-out CloudPhysics result of the switcher above exactly. Gains over default S3-FIFO at k = 0 and k = 40: -0.80% to +0.35% [0.02, 0.80] at 1%, -0.41% to -0.10% at 5%, -0.81% to -0.23% at 10%; none of the k = 40 minus k = 0 differences excludes zero (+1.15% [-0.13, 2.81], +0.31%, +0.58%). More same-source data removes most of the switcher's losses, but it does not make it beat default S3-FIFO at 5% or 10%, and at 1% it stays below the margin rule (+0.53% on the same traces) that uses no extra data. The switcher's cross-validated score on its own training set falls as CloudPhysics traces are added (+1.88 to +0.86 points at 1%), so the larger training set mostly makes the model's estimate of itself more honest.

**Remaining results re-run on corrected rates (`scripts/rerun_reactive.py`, `scripts/average_plans.py`, `gate_switcher.py`, `window_sensitivity.py`, `size_aware.py`).** Policy switching and the hybrid in the tuning table were re-planned from the corrected rates (plans changed on 10 to 16 of 38 traces per cache size). Every simulated plan that serves a window with CACHEUS, LHD or LeCaR is now the mean of 5 executions, because one execution is one random draw (at a 1% cache CACHEUS moves by 10 to 14 hit-rate points per window between runs on msr:prxy_0). Over default S3-FIFO, the hybrid is now +1.49% [0.32, 3.33] at 1%, -0.06% at 5% and -0.34% at 10% (previously +1.00%, -0.27%, -0.51%); policy switching +1.32% [0.18, 3.15], -0.19%, -0.51%; the margin rule +1.67% [0.50, 3.49], -0.34%, -0.57%. The per-window ceiling over default is +2.30%, +2.28% and +3.07%. The switch-or-stay classifier, re-run on corrected rates, is no longer negative at 1%: trained on the test cache size it gains +1.66% [0.50, 3.47] (better on 20 traces, worse on 4), pooled over sizes +1.13% [0.09, 2.86]; at 5% and 10% it stays within noise (+0.02%, +0.26%). With 250k, 500k and 1M windows the margin rule gains +1.52%, +1.00% and +1.03% at 1% and -1.21%, -0.66% and +0.08% at 10%, so the size effect does not depend on window length. The real-object-size results change by at most 0.5%.

**What information would a switcher need? (`scripts/info_value.py`).** The learned switcher (same experts, regressors, model selection and cost rule, leave-one-source-out) is given more information about the next window, and plans are scored with the corrected rates minus the switching cost. Adding a perfect forecast of the next window's workload features (one-hit share, reuse-gap histogram and the rest) to what it already sees changes its gain by +0.28% [-0.21, +1.07] at 1%, -0.33% at 5% and +0.39% at 10%, all within noise; the next window's workload features alone do no better. Knowing the next window's actual expert gains is worth +1.68%, +1.08% and +2.19% over default S3-FIFO. The workload statistics we compute do not carry the information the switcher is missing even with perfect foresight; what it lacks is direct evidence of how the policies will perform next.

**Replication on 40 fresh CloudPhysics traces (`scripts/replication.py`, protocol committed before running).** The
controller, trained only on the 21 Alibaba/Meta/MSR traces, was tested unchanged on w60-w99 (never test traces
before). Primary claims at 1% did not replicate with significance: margin rule (exact) +0.26% [-0.03, +0.65],
classifier +0.19% [-0.09, +0.58], margin rule with 5% shadows +0.33% [-0.19, +1.12] (Holm p = 0.45, 0.67, 0.67);
at 5% and 10% no rule differs from S3-FIFO. This matches the original 17 CloudPhysics traces (+0.53% [0.04, 1.31]):
by source, the 1% margin-rule gain is +4.55% on Meta (4/4 better), +3.69% on MSR, +0.35% on Alibaba and +0.53% on
CloudPhysics, so the pooled gain comes mostly from Meta and MSR.

## Last additions: 5% shadows for the classifier, hidden costs, byte hit rate, longer traces

**Classifier deciding from 5% shadows (`scripts/gate_switcher.py --shadow 0.05`, `scripts/stats_extra.py`).** The
switch-or-stay classifier was first run only with exact rates. Deciding from the 5%-sampled shadow estimates
(features and the candidate it considers come from the shadows; labels and reported outcomes stay exact; plans with
a randomized policy averaged over 5 runs), trained on the test cache size it gains +1.21% [0.39, 2.31] at 1%
(+0.79% without msr:prxy_0; better on 12 traces, worse on 4; permutation p = 0.004, Wilcoxon p = 0.008, uncorrected),
-0.06% at 5% and +0.08% at 10%. The learned switcher with 5% shadows was already in `switcher_v2_summary*_avg`:
+0.08%, -0.41% and -0.55%.

**Hidden costs (`scripts/hidden_costs.py`, `results/real/hidden_costs.*`).** Shadows hold metadata only. Per-entry
metadata in libCacheSim, measured as the slope of peak memory between caches of 200k and 800k blocks: 96 bytes
(LRU, LFU, ARC, SIEVE), 132 to 142 (S3-FIFO settings), 153 (W-TinyLFU), 192 (CACHEUS), 204 (LHD). Seventeen
shadows hold 0.85x the live cache's entries at 5% sampling (0.17 to 0.23x at 1%), about 2.6% of the cached data at
4 KB blocks (0.5 to 0.7% at 1%). libCacheSim gives every cache a 2^24-bucket hash table by default; a filled
20k-entry cache then takes 134 to 392 MB instead of 7 to 24 MB with a table sized to the cache (2^16). This
prototype keeps the default, so a deployment must size the shadows' tables. Training one fold of the learned
switcher (with ridge/GBR model selection) takes about 22 s, a decision about 1 ms (under 3 ns per request at one
decision per 500k requests); the classifier trains in about 3 ms. Exact per-window rates for 17 candidates take
about 30 s of CPU per trace and cache size natively, about one CPU-hour for the main evaluation.

**Byte hit rate (`scripts/size_aware.py --target bytes`).** With real sizes, the rules now decide by byte hit rate
(switching cost and margin chosen in byte hit rate). On byte miss ratio the margin rule moves from -2.39% to +0.19%
[-0.24, 0.67] at 1% and from -4.73% to -0.61% [-1.31, 0.05] at 10%; re-tuning S3-FIFO is at +0.17% and -0.21%. The
byte-miss-ratio room is small (0.95% and 2.74% with perfect hindsight).

**Longer traces (`scripts/trace_lengths.py`, `scripts/longer_traces.py`).** The 21 traces with at least 12M
requests replayed for 12M requests (24 windows; windows run natively, carry executed natively and checked equal to
`run_plan`). Ceiling 3.51%, 4.15%, 4.78% at 1/5/10%. Margin rule with exact rates +2.30% [0.63, 4.50], +0.32%,
-1.81%; with 5% shadows +1.26% [0.20, 2.48], +0.19%, -2.20% [-4.10, -0.49]. The main study gave +2.63%, -0.20% and
-0.08% on the same 21 traces. Follow-the-winner, re-tuning and the history rule were added in the final week (see
below); with 24 windows the history rule is the best rule at 1% and 5%: exact +2.37% [0.72, 4.56] and +1.66%
[0.46, 2.95], 5% shadows +1.52% [0.48, 2.66] and +1.53% [0.40, 2.80], with 1 to 2.4 switches per trace against 10
to 13 for follow-the-winner. At 10% every rule still loses (history -0.95% exact, -1.42% shadows). Paired against
the plain margin rule (`scripts/longer_tests.py`, Wilcoxon), history is better at 5% (+1.34 points of ARC's misses,
14/6 traces, p = 0.005 exact and 0.007 with shadows) and at 10% (+0.85 and +0.78, 10/1 and 11/0, p = 0.002 and 0.001);
at 1% the difference is small and not significant.

## Final week: history in the decision, where the margin rule loses, online prototype, randomized-policy spread

**Margin rule with history (`scripts/history_rules.py`).** Instead of the last window's lead, the rule ranks
candidates by a smoothed hit rate (mean of the last 2 or 3 windows, or an EWMA with weight 0.5 or 0.3); smoother and
margin are chosen per held-out source. The plain rule's plans come out identical to `margin_switcher.py` (38/38).
At 1% the mean does not move (exact +1.67% to +1.69%, 5% shadows +1.42% to +1.39%) but switches drop by about
half and losing traces go from 6 to 2 (exact) and 7 to 3 (shadows). At 5% and 10% it cuts the loss but does not
turn it into a gain: exact -0.34% to -0.29% and -0.57% to -0.40%; 5% shadows -0.42% to -0.31% and -0.82% to -0.35%
(history minus plain +0.47 [-0.05, +1.07] at 10%). Over 3M requests there are only 5 decisions, so there
is little history to use; on the 12M-request traces it matters more (above).

**Failure analysis (`scripts/failure_analysis.py`).** The executed result splits exactly into choice (was the chosen
policy better than default in that window) and switching (what the switch itself cost). At 1% the gain comes from
staying on a better policy (+1.00 of +1.23 points). At 5% and 10% the losses sit in a few traces (cp:w42, cp:w37,
msr:proj_4, msr:usr_2, msr:web_2) and are about half bad picks in the first window after a switch and half switching
cost far above the average cost the rule plans with. With 5% shadows, 17 of 43 switches at 1% would not have been
made from exact rates.

**Online prototype (`scripts/online_controller.py`).** One loop runs the live cache, the 17 shadows on the 5% sample
and the margin rule request by request, switching with carry at window ends. The online plans equal the offline
ones on 34/38, 37/38 and 34/38 traces at 1/5/10%; every difference involves CACHEUS, LHD or LeCaR, whose shadows are
random too, and deterministic plans give the same hit rates to the last digit. In Python the controller adds about
4 us per request (2.8 to 7 us per request). With a device model (1 us DRAM hit, 100 us SSD read) mean latency is
63.4 vs 62.8 us at 1% (controller faster on 16 traces, slower on 8) and 50.7 vs 51.1 us at 10% (5 faster, 13 slower),
before the Python time.

**Randomized policies (`scripts/random_spread.py`).** The 26 margin-rule plans that use CACHEUS, LHD or LeCaR, run 20
times each: median sd 0.01 points, and only one plan is unstable: msr:prxy_0 at 1% with 5% shadows (CACHEUS), from
-3.5 to +24.0 points over default, 20-run mean +8.3 against +15.6 from the 5 runs used in the study. This is one more
reason the summaries report means without msr:prxy_0.

**Regret backoff (`scripts/backoff_rule.py`).** On top of the history rule: one window after a switch, compare the
live cache's hit rate with the shadow of the policy it left; if the switch lost, the margin becomes 2m + 1 for the
rest of the trace. Nothing is tuned. Over 3M requests it changes almost nothing (backoff minus history between -0.01
and +0.10 at every size). On the 12M-request traces it helps at 10% (exact -0.95% to -0.49%, shadows -1.42% to
-1.10%) and hurts at 5% exact (+1.66% to +1.22%), none of it significant (p 0.43 to 0.84). We keep the history rule
without backoff.

**Predicting switching cost (`scripts/switch_cost_predictor.py`).** For 586 executed switches we measured the share of
the target shadow's blocks that the current shadow already holds at the boundary. Switches in the lowest overlap
quartile (under 0.44) cost 0.77 points against about 0.2 for the rest, and the rank correlation is significant
(rho -0.16, p 8e-5), but a fitted linear cost does not predict single switches better than the constant mean
(leave-one-source-out MAE 0.79 vs 0.80): the costs are too heavy-tailed for one feature.

**Why switching works at 1% and not at 10% (`scripts/break_even.py`, `scripts/fig_break_even.py`).** At each window
boundary we took the candidate that led default S3-FIFO in the window just finished and looked at its lead in the next
window (exact rates). At a 1% cache the lead carries over almost in full (slope of next-window lead on seen lead 0.98
over 3M requests, 0.95 over 12M). At 5% only about a quarter of it does (0.23 and 0.29), and at 10% half or less
(0.47 over 3M, -0.03 over 12M); over 12M requests at 10%, leads above 8 points are followed by -0.27 on average. With switching costs
of 0.5 to 0.8 points, a switch at 10% loses about half the time whatever lead triggered it. This is the reason the
rules gain at 1% and not at 10%, more than any detail of the rules. Figure: `results/real/figures/fig12_break_even.png`.

**Persistence-weighted history rule (`scripts/persistence_rule.py`, rule `persist` in `longer_traces.py`).** The
break-even result suggests a rule that measures lead persistence on its own trace instead of assuming it. At each
boundary the controller regresses each candidate's lead over default on its lead one window earlier, over the windows
seen so far (through the origin, clipped to [0, 1], 1 until three windows are seen), and applies the history rule to
the lead times that slope. Smoother and margin are chosen per held-out source as before. On the 12M-request traces
(executed with carry): 1% +2.34% exact, +1.51% shadows (same as history); 5% +1.91% [0.83, 3.10] exact, +1.68%
[0.59, 2.93] shadows; 10% -0.47% exact and +0.30% [-1.32, 1.81] with 5% shadows, the first rule that does not lose at
10% with shadows. Paired against the plain margin rule it is better at 5% (+1.59 and +1.49 points, p = 0.002 and
0.007) and at 10% with shadows (+2.50, 18 of 19 traces, p < 0.001); against the history rule the gain at 10% with
shadows is +1.72 (10/4, p = 0.011), elsewhere small and not significant (`results/real/longer_traces_tests.txt`).

**More decisions or more trace? (`longer_traces.py --requests 3000000 --window 250000`, `scripts/phase_analysis.py`).**
The history and persistence rules gain at 5% only on the 12M-request traces. Two explanations: more decisions, or
the later part of the traces. Over the same first 3M requests with 12 windows of 250k (all 38 traces), every rule at
5% still loses (history -0.64% exact, -0.46% shadows; persistence -0.71% and -0.39%) and at 1% they match the main
study (about +1.7% exact, +1.4% shadows). With 24 windows of 125k the picture is the same (5%: history -0.39% exact,
-0.65% shadows; persistence -0.38% and -0.72%). More decisions alone do not help. On the 12M traces, scoring the same
executed plans on windows 2-6 and 7-24 separately puts the 5% gain in the later part: history +2.26% and persistence
+2.54% on windows 7-24 against -0.36% and -0.23% on windows 2-6 (exact). At 10% with shadows, the persistence rule is
the only one that does not lose in either part (+0.21% and +0.30%), while the margin rule loses -2.57% late.

**Native controller in C (`native/controller.c`, `native/build.sh`, `scripts/native_bench.py`).** The controller as
it would be deployed, on libCacheSim v0.3.5 (the version behind the Python bindings used everywhere else): the live
cache, 17 shadows on the 5% hash sample, the margin, history or persistence rule at window ends, and carry switching,
all in one pass with the requests held in memory. It reproduces the Python results: on the 38 traces x 3 sizes with
the margin rule, 104/114 plans equal the Python online controller's and 97/98 deterministic plans give the same
per-window hit rates; the rest involve CACHEUS, LHD or LeCaR, whose shadows are random. On the 12M-request traces
with the persistence rule all 44 deterministic plans that match give identical hit rates. Cost: the controller adds
a median of 395, 499 and 529 ns per request at 1/5/10% caches (12M traces: 378 to 469 ns) on top of 130 to 360 ns
for the live cache alone in the simulator. Of that, about 100 ns is the per-block bookkeeping that carry needs and
about 425 ns the 17 shadows; a smaller candidate set would cut the second part roughly in proportion. Against a
100 us SSD read this is under 0.5% of one miss. Memory: libCacheSim's default hash tables (2^24 buckets per cache)
take 3.7 to 3.9 GB for 18 caches; with tables sized to each cache the controller needs 255 to 370 MB against 96 MB
for the live cache alone (3M requests; the request array is included in both).

**Frozen settings and confirmation (`scripts/freeze_rules.py`, `results/real/frozen_rules.json`,
`scripts/confirm_new_traces.py`).** Before any confirmation run, the settings of the margin, history and persistence
rules were chosen once on all 21 long traces and committed. The confirmation replays traces that played no part in
designing or tuning these rules with the native controller and those settings, unchanged.

- *92 never-used traces* (`scripts/fetch_new_traces.py`; the list was picked at random with seed 598 and committed
  before download: 30 Alibaba, 30 CloudPhysics, 30 Tencent (a provider we never used), 1 MSR, 1 Meta; up to 12M
  requests each). Persistence rule on 5% shadows: +0.78% [0.36, 1.29] at 1%, +1.62% [0.56, 2.81] at 5%, +1.58%
  [0.66, 2.58] at 10% of ARC's misses over default S3-FIFO (sign-flip p 0.0003, 0.003, 0.0007), better/worse on
  28/12, 48/27 and 45/23 traces, 0.7 to 1.6 switches per trace. Positive on each of the three large sources at 5%
  and 10%. The margin rule on the same traces: +0.81% [0.38, 1.31], +1.11% [-0.39, 2.49], +0.87% [-0.06, 1.90]
  with 1.7 to 5.4 switches; the persistence rule is not significantly better than it trace by trace (Wilcoxon p
  0.97, 0.64, 0.054), but its intervals stay above zero at every size and it switches about a third as often.
- *40 extra CloudPhysics traces* (w60-w99, up to 10M requests; used before only for the 3M learning curve and
  replication, never for the long-trace rules): +0.36% [0.08, 0.70] at 1% (p 0.03), -0.06% and +0.20% at 5% and 10%
  (not different from zero). The rule does not lose here, but most of its gain does not carry over to this group.
- *Library version.* libCacheSim v0.3.5, behind every other result here, has W-TinyLFU and S3-FIFO bugs fixed later
  (W-TinyLFU sketch counting, an SLRU rounding leak, S3-FIFO frequency width). `native/build.sh master` builds the
  controller on commit 7f5efb5 with those fixes. On the 92 new traces the persistence rule gives +0.81% [0.39,
  1.32], +1.80% [0.85, 2.84] (better than the margin rule, Wilcoxon p 0.016) and +0.94% [-0.02, 1.96] (p 0.064)
  at 1/5/10%: the 1% and 5% results hold, the 10% one weakens to borderline. On 35 of our own traces (all of
  ali, cp and meta, 6 of the msr ones; up to 12M requests, the run was stopped before the last MSR traces), the
  fixed library gives +0.84% [0.23, 1.58] at 1%, +0.44% [-0.18, 1.22] at 5% and -0.54% [-1.52, 0.27] at 10%; the
  margin rule loses -1.51% at 10% there. So with the fixed library our own traces support the 1% claim only, and the
  persistence rule's main value at 5% and 10% is that it loses much less than the margin rule
  (`results/real/confirm_new_traces_new_libmaster.txt`, `results/real/confirm_new_traces_libmaster.txt`).
- W-TinyLFU alone loses to default S3-FIFO on the new traces (-8.3%, -5.8%, -6.6%): the gains do not come from
  one policy that is simply better.

**Headroom versus persistence on 174 traces (`scripts/native_rates.py`, `scripts/native_analysis.py`,
`scripts/fig_headroom_persistence.py`).** Every candidate run alone, with the fixed library, on all traces we have
(38 study, 4 extra MSR, 40 extra CloudPhysics, 92 new; up to 12M requests; one Tencent trace skipped at 1% because
its 26-block cache crashes a policy). Switching-only headroom (best policy in every window minus the best single
policy, both in hindsight) grows with cache size: +0.23, +0.53, +0.75 points at 1/5/10%. Lead persistence falls:
0.74, 0.41, 0.30. Switching has the most to offer exactly where its signal is least reliable. Per trace, persistence
predicts the persistence rule's gain on the new traces (Spearman rho +0.46, +0.55, +0.56, p < 2e-5) while the
headroom does not (rho -0.01, -0.26, -0.40). Figure: `results/real/figures/fig13_headroom_persistence.png` (right
panel: persistence clipped to [-1, 1.5]).

**Break-even rule without a tuned margin (rule `model` in `native/controller.c`).** If a lead L decays by a factor
rho per window, switching is worth L*rho/(1-rho) against a cost C, so the controller switches when the smoothed lead
exceeds C(1-rho)/rho, with rho measured online and C the switching cost measured on the study traces. Added after the
first confirmation runs. On the 92 new traces (fixed library): +0.95% [0.51, 1.47], +1.82% [0.83, 2.88], +0.87%
[-0.12, 1.93] at 1/5/10%, the same as the tuned persistence rule (+0.81%, +1.80%, +0.94%), with no margin to tune.

**How leads decay (`scripts/lead_decay.py`).** The break-even rule assumes geometric decay (the lead k windows later
is rho^k of the lead). On all traces the decay is slower than that after the first window: at 5%, 0.41, 0.35, 0.27,
0.20 of the lead remain after 1 to 4 windows (geometric would give 0.41, 0.17, 0.07, 0.03); at 10%, 0.30, 0.14, 0.14,
0.15. Leads look like a lasting part plus noise that is gone after one window, so the one-window slope estimates the
share of a lead that is real. Under that reading a switch with lead L pays rho * L * H - C over a horizon of H
windows, which is the persistence rule (switch if rho * L > C / H, the margin playing the part of C / H). The
break-even rule rests on the geometric assumption, which these numbers do not support, yet gains about the same.

**Sensitivity on the 92 new traces (fixed library, frozen settings).** Shadow sampling 1%: +0.68% [0.27, 1.16],
+0.40% [-1.61, 1.79], +0.52% [-0.38, 1.49]. 5% (main): +0.81%, +1.80%, +0.94%. 10%: +0.88% [0.44, 1.43], +1.72%
[0.86, 2.70], +1.14% [0.14, 2.24]. The larger caches need the larger samples; at 10% sampling every interval is
above zero.
Six candidates instead of 17 (default S3-FIFO, ARC, LRU, LFU, W-TinyLFU, SIEVE; picked as one per family, no
randomized policy): +0.71% [0.30, 1.24], +1.50% [0.62, 2.50], +1.20% [0.26, 2.21], about the same as with all 17,
for about a third of the shadow work: the controller adds 156 ns per request instead of 430 (median, 38 study
traces at 5%, `scripts/native_cands_cost.py`; another job was running on the second core during this measurement).
Window length (settings still the ones frozen for 500k windows): 250k windows +0.64% [0.08, 1.24], +1.66% [0.74,
2.71], +1.09% [0.23, 2.07]; 1M windows +0.80% [0.38, 1.33], +1.54% [0.68, 2.49], +1.27% [0.33, 2.31]. The break-even
rule with 1M windows: +0.92%, +1.77%, +1.32%, all intervals above zero.

**Baselines on the new traces (`scripts/baselines.py`, fixed library).** Tuning one policy on our 38 study traces
picks default S3-FIFO itself at every cache size, so "tune once" gives nothing. The adaptive policies in the candidate
set lose to it on the new traces: ARC -1.0%, -2.2%, -1.7%; LeCaR -5.1%, -6.1%, -5.0%; CACHEUS -4.3%, -5.5%, -5.6% at
1/5/10%. The best single policy per trace in hindsight (not reachable) is +1.40%, +3.32%, +3.73%; the persistence rule
gets +0.81%, +1.80%, +0.94%, i.e. about 58%, 54% and 25% of that, without knowing the trace in advance.

**Ablation: what the persistence rule's gain comes from (fixed library, 92 new traces, frozen settings).** Margin rule
+0.84%, +0.53%, +0.71% at 1/5/10%; history rule alone (smoothed rates, no persistence weighting) +0.84%, +1.79%,
+0.96%; persistence rule +0.81%, +1.80%, +0.94%. The gain over the margin rule comes from deciding on smoothed rates
(fewer switches on one-window leads: 5.4 to 1.9 switches per trace at 5%). Weighting the lead by persistence adds
nothing measurable on top; it only cuts switches a little further (1.9 to 1.5). So persistence is the right way to
explain when switching pays, but in these data the decision rule does not need it beyond smoothing.

**Beyond block caches (`scripts/fetch_beyond_block.py`).** 26 key-value, CDN and photo traces (18 Twitter clusters,
3 Meta CDN, 2 Meta KV, 2 Wikipedia CDN, 1 Tencent photo; picked before replay, object sizes ignored, the larger files
cut to a 400 MB prefix). With every policy alone (all 26; the C reader of the fixed library skips zero-size records
of some key-value traces), the picture is the reverse of block storage: leads last (persistence 0.99, 0.86,
0.84 at 1/5/10%) but switching has almost nothing to add (switching-only headroom +0.04, +0.04, +0.06 points). The best
policy for such a trace is stable, which is a case for tuning once, not for switching. The rules with frozen settings
rarely switch there (0.2 to 0.9 switches per trace) and gain +1.66%, +0.85%, +0.54% (persistence rule; only the last
interval excludes zero), mostly from Twitter. Block storage is where switching has something to offer, and also where
its signal is least reliable.

**Adaptive S3-FIFO: re-tuning in place instead of switching (`native/adaptive_s3fifo.c`,
`scripts/adaptive_s3fifo_eval.py`).** The gap decomposition says switching cost takes up to 2 points at a 10% cache.
Within S3-FIFO the small-queue share s and the promotion threshold t can be changed on the running cache without
rebuilding it, so a change costs nothing beyond the policy's own adjustment. The program has its own S3-FIFO (within
0.03 hit-rate points of libCacheSim's on spot checks; both sides of every comparison use it), 8 miniature shadows
of the study's (s, t) settings on the 5% sample, and takes the setting with the best EWMA-smoothed shadow rate at
each window end. EWMA weight and margin were chosen on the 38 study traces (weight 0.3 at 1% and 10%, none at 5%;
margin 0) and frozen before the test. On the 92 new traces: +0.73% [0.42, 1.12], +1.56% [0.95, 2.26], +1.47%
[0.88, 2.16] at 1/5/10%, better on 60/67/67 traces and worse on 29/24/25. Against switching whole policies
(`scripts/adaptive_vs_switching.py`) the means are not different (p 0.07, 0.98, 0.12), but in-place tuning is much
safer: it loses more than 1% of ARC's misses on 0, 5 and 7 traces against 1, 17 and 15 for switching, and at 10% its
interval is clear of zero where switching's is not. The two win on different traces: the better of the two per
trace would give +1.05%, +2.53%, +2.26%.

**Hybrid: in-place tuning plus family switches (`adaptive_s3fifo --hybrid`, `scripts/hybrid_eval.py`).** Since
in-place tuning and switching whole policies win on different traces, the hybrid keeps S3-FIFO re-tuned in place and
moves to another family (LRU, LFU, ARC, LeCaR, CACHEUS, SIEVE, W-TinyLFU, LHD) only when the persistence rule finds a
lasting lead, all with settings frozen before (no tuning on these traces). On the 92 new traces it makes 0.5 to 1.1
family switches per trace and gains +0.93%, +1.66%, +0.93% at 1/5/10%: no better than in-place tuning alone
(+0.20, +0.10, -0.54; p 0.53, 0.84, 0.12) and with more losing traces (losses over 1%: 7, 15, 22 against 0, 5, 7).
The family switches bring back the risk that in-place tuning removed. The practical recommendation from these data:
tune S3-FIFO in place, do not switch families.

**Wider in-place grid (`adaptive_s3fifo --wide`).** 15 settings (s in {0.01, 0.05, 0.1, 0.2, 0.4} x t in {1, 2, 3})
instead of 8, tuned on the 38 study traces (EWMA 0.3, margin 0 at every size; study gains +1.50%, +1.23%, +0.67%) and
frozen. On the 92 new traces: +0.82% [0.51, 1.23], +2.09% [1.46, 2.80], +1.72% [1.10, 2.42] at 1/5/10%, better on
71, 75 and 66 traces and worse on 21, 17 and 26. This is the strongest result of the project: larger and far more
consistent than switching whole policies (+0.81%, +1.80%, +0.94%, better on 29/48/43 traces).

**Policies from the literature and the offline optimum (`scripts/literature_baselines.py`).** On the 92 new traces,
every policy from the literature we could run loses to default S3-FIFO at every size: LIRS (-3.4%, -1.2%, -2.1%), 2Q
(-1.1%, -1.2%, -1.1%), Hyperbolic, CAR, SLRU (-4% to -13%), QD-LP (-0.7%, -0.8%, -0.7%), S3-LRU (-1.5%, -1.4%, -1.2%)
and ARC (-1.2%, -2.2%, -1.7%). CLOCK-Pro is left out: libCacheSim's version gives hit rates far below LRU at unit
sizes. Belady, the offline optimum, is +16%, +26% and +27%: every online method here, ours included, closes only a
small part of that gap. The learned policies were run on 24 of the traces at a 5% cache (they take minutes per run):
GL-Cache -8.9%, LRB +1.4% [-0.7, 3.7], 3L-Cache +2.1% [0.0, 4.5]; on the same traces the wide adaptive S3-FIFO gives
+2.1% [0.9, 3.6], better on 21 and worse on 3 (3L-Cache 14 and 10), switching whole policies +1.0%. Run time for one
12M-request replay (median of 3 traces, single thread, including reading the trace): LRB 717 s, 3L-Cache 30 s,
adaptive S3-FIFO 3.7 s, static S3-FIFO 2.7 s (`results/real/learned_cost.txt`).

**In-place tuning against fixed settings (`scripts/s3fifo_static_grid.py`).** Every one of the 15 settings run as a
fixed S3-FIFO on the study and new traces. Picking the best fixed setting on the study traces (s=0.1, t=3 at 1% and
5%, s=0.05, t=3 at 10%) and using it on the new traces gives only +0.10%, +0.27%, +0.28%. The best fixed setting per
trace in hindsight gives +1.04%, +2.50%, +2.71%; in-place tuning gets +0.82%, +2.09%, +1.72%, i.e. 79%, 84% and 63% of
that without knowing the trace. The gain comes from adapting, not from a better default.

**In-place tuning on key-value, CDN and photo traces.** On the 26 traces of `fetch_beyond_block.py` (frozen
settings): +1.91% [0.20, 5.16], +1.13% [0.36, 2.14], +0.77% [0.28, 1.37], better on 18, 18 and 16 traces and worse on
2, 2 and 5. Unlike switching whole policies, it helps there too.

**Sampling and cost.** With 1% shadow sampling: +0.80%, +2.00%, +1.67%; with 10%: +0.84%, +2.08%, +1.76% (5%:
+0.82%, +2.09%, +1.72%). In-place tuning hardly depends on the sampling rate, unlike switching whole policies.
Cost (`scripts/adaptive_cost.py`, 38 study traces, 5% cache, 3M requests): 214 against 103 ns per request for the
static S3-FIFO in our implementation (+99 ns, median; another job ran on the second core), peak memory unchanged at
the median (96 MB including the 24 MB request array).

**In-place tuning on the 40 extra CloudPhysics traces, and which settings it picks.** On w60-w99 (fixed library, ARC
from `native_rates_master.csv`, frozen settings): +0.30% [0.08, 0.54], +0.55% [0.09, 1.03], +0.86% [0.31, 1.35] at
1/5/10%, better on 30, 28 and 33 of 40 traces. Smaller than on the new traces, but positive at every size (the
switching rules gained about nothing on this group). Over
the new traces the chosen settings move away from the default most of the time: at 5% and 10% caches the smallest
small queue (1%) is chosen in 42% and 47% of windows and a promotion threshold of 1 in 55% and 56%; at 1% the choices
spread over all small-queue sizes. The default (s=0.1, t=2) is the choice only a small share of the time, and the
grid's edges are used often, so a wider grid may help further.

## Checking our S3-FIFO against libCacheSim, and SIEVE and W-TinyLFU on their own

In-place tuning needs an S3-FIFO whose settings can change while it runs, so `native/adaptive_s3fifo.c` has its
own. Compared with libCacheSim's S3-FIFO at the default setting on every window of the 92 new traces, it was
close on most traces but more than 1 point of hit rate apart on 27 of 272 trace-size pairs, and 19.6 points
apart on CloudPhysics w50 at a 5% cache. The cause is the first fill of an empty cache: libCacheSim puts new
blocks straight into the main queue once the small queue is full and nothing has been evicted yet, while ours
always went through the small queue. On traces whose first blocks stay hot, that difference lasts for the
whole run. `--compat 7` adds libCacheSim's three behaviours (bit 1: that warm-up rule, which alone explains
the w50 gap; bit 2: a ghost of 0.9 times the cache without duplicate IDs; bit 4: libCacheSim's order of
eviction between the two queues). With it the two agree closely:

```
C S3-FIFO, first version, vs libCacheSim S3-FIFO (s=0.1, t=2), new traces: 272 trace-sizes, 5328 windows
  per-window |hit-rate difference|: median 0.079, 95th pct 2.813, max 40.948 points
  per-trace mean over windows 2..n: median 0.076, max 19.623 points; over 1 point on 27

C S3-FIFO, with libCacheSim's warm-up, ghost and eviction order (--compat 7), vs libCacheSim S3-FIFO (s=0.1, t=2), new traces: 272 trace-sizes, 5328 windows
  per-window |hit-rate difference|: median 0.016, 95th pct 0.415, max 13.410 points
  per-trace mean over windows 2..n: median 0.021, max 2.116 points; over 1 point on 1

Standalone policies vs default S3-FIFO, new traces (% of ARC's misses, windows 2..n)
  1%:  Sieve -14.80 [-23.26, -8.47] better 1/91  WTinyLFU -11.66 [-14.64, -8.81] better 7/91  ARC -1.02 [-1.66, -0.35] better 30/91
  5%:  Sieve -14.02 [-21.34, -8.84] better 9/92  WTinyLFU -16.59 [-22.41, -11.54] better 16/92  ARC -2.21 [-4.31, -0.62] better 32/92
  10%:  Sieve -11.79 [-18.34, -7.24] better 13/92  WTinyLFU -21.55 [-28.40, -15.68] better 15/92  ARC -1.67 [-3.14, -0.21] better 38/92
```

In-place tuning, re-run with `--compat 7` for the live cache, the static baseline and the shadows (rule
settings re-tuned on the study traces the same way; they came out the same, EWMA weight 0.3 and margin 0):

```
ADAPTIVE S3-FIFO (test phase). Gain over static S3-FIFO(0.1,2), same implementation, % of ARC's misses
  cache 1% (92 traces)
    adaptive   +0.93% [+0.61, +1.33] | better/worse 74/18 | changes per trace 5.2
  cache 5% (92 traces)
    adaptive   +2.14% [+1.44, +2.92] | better/worse 66/26 | changes per trace 5.8
  cache 10% (92 traces)
    adaptive   +1.86% [+1.20, +2.62] | better/worse 66/26 | changes per trace 6.0
```

The first version's numbers (+0.82 / +2.09 / +1.72) were slightly lower; the conclusions do not change.

Reproduce:

```
python scripts/adaptive_s3fifo_eval.py --phase tune --wide --compat 7 --out results/real
python scripts/adaptive_s3fifo_eval.py --phase test --wide --compat 7 --out results/real
python scripts/standalone_and_check.py
```

## Fixed settings, sampling rate and the hybrid with `--compat 7`

The remaining in-place checks re-run with the libCacheSim-compatible S3-FIFO. `results/lcs` is a copy of
`results/real` in which the `_lcs` files take the place of the first-version ones; outputs were copied back here
with an `_lcs` suffix.

```
FIXED S3-FIFO SETTINGS VS IN-PLACE TUNING (15-setting grid, own S3-FIFO). Gain over S3-FIFO(0.1,2) in % of ARC's misses, mean [95% CI] | better/worse
  cache 1% (92 new traces; on the study traces s0.1_t3 was best at +0.43%)
    tuned once (s0.1_t3)         +0.11% [+0.03, +0.22] | 51/40
    best fixed (hindsight)       +1.09% [+0.78, +1.48] | 91/0
    adaptive (in place)          +0.93% [+0.62, +1.33] | 74/18
  cache 5% (92 new traces; on the study traces s0.1_t3 was best at +0.82%)
    tuned once (s0.1_t3)         +0.34% [+0.09, +0.66] | 43/49
    best fixed (hindsight)       +2.64% [+1.98, +3.40] | 89/0
    adaptive (in place)          +2.14% [+1.45, +2.93] | 66/26
  cache 10% (92 new traces; on the study traces s0.05_t3 was best at +0.75%)
    tuned once (s0.05_t3)        +0.20% [-0.39, +0.78] | 53/39
    best fixed (hindsight)       +2.66% [+2.04, +3.39] | 88/0
    adaptive (in place)          +1.86% [+1.21, +2.61] | 66/26
```

```
1% shadows:
ADAPTIVE S3-FIFO (test phase). Gain over static S3-FIFO(0.1,2), same implementation, % of ARC's misses
  cache 1% (92 traces)
    adaptive   +0.92% [+0.60, +1.30] | better/worse 71/21 | changes per trace 5.8
  cache 5% (92 traces)
    adaptive   +2.12% [+1.44, +2.91] | better/worse 71/21 | changes per trace 6.0
  cache 10% (92 traces)
    adaptive   +1.84% [+1.18, +2.60] | better/worse 63/29 | changes per trace 6.4

10% shadows:
ADAPTIVE S3-FIFO (test phase). Gain over static S3-FIFO(0.1,2), same implementation, % of ARC's misses
  cache 1% (92 traces)
    adaptive   +0.95% [+0.63, +1.34] | better/worse 76/16 | changes per trace 4.8
  cache 5% (92 traces)
    adaptive   +2.15% [+1.46, +2.92] | better/worse 68/24 | changes per trace 5.4
  cache 10% (92 traces)
    adaptive   +1.85% [+1.20, +2.61] | better/worse 66/26 | changes per trace 6.0
```

```
HYBRID CONTROLLER (in-place S3-FIFO tuning + persistent family switches), 92 new traces, fixed library, frozen settings. Gain over static S3-FIFO in % of ARC's misses, mean [95% CI] | better/worse | losses over 1%
  cache 1% (92 traces; family switches per trace 0.33)
    hybrid     +0.92% [+0.50, +1.43] | 62/30 | 2
    adaptive   +0.73% [+0.42, +1.12] | 60/29 | 0
    switching  +0.81% [+0.39, +1.32] | 29/11 | 1
    hybrid minus adaptive: +0.20 (39/53, Wilcoxon p 0.626)
    hybrid minus switching: +0.12 (56/36, Wilcoxon p 0.033)
  cache 5% (92 traces; family switches per trace 0.92)
    hybrid     +2.07% [+1.11, +3.15] | 61/31 | 14
    adaptive   +1.56% [+0.95, +2.26] | 67/24 | 5
    switching  +1.80% [+0.85, +2.84] | 48/26 | 17
    hybrid minus adaptive: +0.51 (47/45, Wilcoxon p 0.409)
    hybrid minus switching: +0.26 (53/39, Wilcoxon p 0.237)
  cache 10% (92 traces; family switches per trace 0.89)
    hybrid     +1.74% [+0.92, +2.64] | 65/27 | 14
    adaptive   +1.47% [+0.88, +2.16] | 67/25 | 7
    switching  +0.94% [-0.02, +1.96] | 43/26 | 15
    hybrid minus adaptive: +0.27 (51/41, Wilcoxon p 0.146)
    hybrid minus switching: +0.81 (54/38, Wilcoxon p 0.002)
```
("adaptive" in the hybrid table is the first, 8-setting version from the first implementation, kept as it was.)

Reproduce:

```
cp -r results/real results/lcs   # then copy each *_lcs file over its first-version name
S3_COMPAT=7 python scripts/s3fifo_static_grid.py --set study --out results/lcs
S3_COMPAT=7 python scripts/s3fifo_static_grid.py --set new --shard 0/2 --out results/lcs
S3_COMPAT=7 python scripts/s3fifo_static_grid.py --set new --shard 1/2 --out results/lcs
S3_COMPAT=7 python scripts/s3fifo_static_grid.py --summary --out results/lcs
python scripts/adaptive_s3fifo_eval.py --phase test --wide --compat 7 --rate 0.01 --out results/real
python scripts/adaptive_s3fifo_eval.py --phase test --wide --compat 7 --rate 0.1 --out results/real
S3_COMPAT=7 python scripts/hybrid_eval.py --out results/lcs
```

## In-place tuning inside CacheLib (`native/cachelib/mm2q_tune.cpp`, `scripts/cachelib_eval.py`)

CacheLib (Meta's cache library), its 2Q policy (an `Lru2QAllocator` pool, MM2Q), re-tuned while serving requests with
`CacheAllocator::overridePoolConfig`. The live cache stores 4000-byte values; 9 miniature CacheLib caches run the
hot/cold splits {10,30,60,80} x {10,30,60} (valid pairs) on a hash sample; at each window end the live pool moves to the
best (EWMA 0.3). LRU refresh time is 0 so every hit counts. CacheLib is built with its own `getdeps.py`
(see `native/cachelib/CMakeLists.txt`); trace IDs are dumped with `native/dump_ids`.

```
CACHELIB (Lru2QAllocator / MM2Q), 12 traces, first 12M requests, ~5% cache, 4000-byte values. In-place tuning of the hot/cold split vs CacheLib's default (30/30), windows 2..n: mean [95% CI] | tuned better/worse
  misses saved (% of fixed)  +2.50 [+0.49, +4.78] | 10/2
  hit ratio change (points)  +0.79 [-0.12, +1.76] | 10/2
  splits in force after the first window: default 30/30 in 6% of windows; most common 10/10
  replay time: fixed median 12 s, tuned median 43 s (shadows are full CacheLib caches of at least 64 MB or the live cache's size, so the sample is larger than 5% on small caches)
```

Reproduce:

```
python3 <CacheLib>/build/fbcode_builder/getdeps.py --allow-system-packages build cachelib --no-tests --scratch-path <scratch>
P=$(ls -d <scratch>/installed/* | tr '\n' ';')
cmake -S native/cachelib -B native/cachelib/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$P" -DCL_INSTALLED=<scratch>/installed
cmake --build native/cachelib/build
python -u scripts/cachelib_eval.py
```

All new traces at 1% and 5% caches (`python -u scripts/cachelib_eval.py --all`, optionally a second worker with
`--all --reverse`; caches under 8 MB are skipped because CacheLib needs at least two 4 MB slabs, which leaves out 3
traces at 1% and 1 at 5%).

Our first version of this run showed no gain at 1% (-0.37% of fixed's misses, 12 traces losing more than 1% of ARC's
misses). The cause was our shadow sizing, not CacheLib: each shadow was at least 64 MB, and at 1% the live cache is
under 64 MB on about half the traces, so the shadows modeled a cache up to 20 times larger than the live one and
picked splits that suit a large cache. The worst traces were all small caches (12 to 40 MB). Shadows are now never
larger than the live cache (below 64 MB they are full copies of it, sample rate 1), and the tuned runs on those caches
were redone (`--rerun-small`, results/real/cachelib_small_raw.csv). The three worst traces went from -13.8, -13.3 and
-5.3% of fixed's misses to +8.8, +7.6 and +8.4%:

```
CACHELIB (Lru2QAllocator / MM2Q), all new traces, first 12M requests, 4000-byte values. In-place tuning of the hot/cold split vs CacheLib's default (30/30), windows 2..n: mean [95% CI] | tuned better/worse
  cache 1% (89 traces)
    misses saved (% of fixed)  +1.12 [+0.70, +1.61] | 71/18
    gain (% of ARC's misses)   +1.35 [+0.76, +2.11] | 71/18
    hit ratio change (points)  +0.52 [+0.31, +0.77] | 71/18
    losses over 1% of ARC's misses: 1
  cache 5% (91 traces)
    misses saved (% of fixed)  +1.90 [+1.31, +2.52] | 74/16
    gain (% of ARC's misses)   +2.07 [+1.41, +2.78] | 74/16
    hit ratio change (points)  +0.59 [+0.38, +0.80] | 74/16
    losses over 1% of ARC's misses: 2
```

The lesson carries over to any shadow-based tuner: a miniature cache has to model the live cache's size, and a floor
on the shadow size for the sake of the cache library breaks that on small caches unless the sample rate is capped
at 1 and the shadow shrinks with the live cache.

## In-place tuning on a live data path (`native/blockcache.c`, `scripts/blockcache_eval.py`)

A block cache with real data: 4 KB buffers in memory, misses read from a 1 GB file of random bytes with `O_DIRECT`
(no page cache), hits copied out of the cache. Eviction is our S3-FIFO with libCacheSim's behaviour; `--tune` adds the
15 shadows and the in-place rule exactly as in the simulator. Trace block IDs are hashed onto the file and every
request is a read. 12 new traces (seed 598, 4 per source), 5% cache, fixed vs tuned run alternately on an otherwise
idle machine, single thread. Hit ratios and disk reads are deterministic; throughput depends on a shared virtual disk
and moves between runs (an earlier run of the same experiment gave +1.37% [-2.58, +6.29]).

```
LIVE BLOCK CACHE (12 new traces, 5% cache, first 12M requests, 4 KB blocks, O_DIRECT reads from a 1 GB file). Tuned in place vs fixed S3-FIFO(0.1,2): mean [95% CI] | tuned better/worse
  disk reads saved (%)         +3.04 [+0.81, +6.00] | 9/3
  throughput change (%)        +2.69 [+0.49, +5.58] | 9/3
  hit ratio change (points)    +1.00 [+0.17, +1.95] | 9/3
  p50 latency change (us)      +0.00 [+0.00, +0.00] | 0/0
  p99 latency change (us)      -6.40 [-16.00, +0.00] | 2/0
  time in shadows and decisions: median 179 ns per request; fixed cache median 61107 req/s, p50 1.0 us
```

Reproduce:

```
dd if=/dev/urandom of=/home/claude/backing.bin bs=1M count=1024
python -u scripts/blockcache_eval.py --backing /home/claude/backing.bin --nreq 12000000
```

With only the first 3M requests (6 windows, most of them warm-up) the gains are smaller:

```
LIVE BLOCK CACHE (12 new traces, 5% cache, first 3M requests, 4 KB blocks, O_DIRECT reads from a 1 GB file). Tuned in place vs fixed S3-FIFO(0.1,2): mean [95% CI] | tuned better/worse
  disk reads saved (%)         +2.34 [-0.92, +6.96] | 7/5
  throughput change (%)        +4.55 [+0.13, +9.97] | 8/4
  hit ratio change (points)    +0.48 [-0.63, +1.74] | 7/5
  p50 latency change (us)      -0.01 [-0.02, +0.00] | 1/0
  p99 latency change (us)      +0.94 [-6.79, +9.60] | 1/1
  time in shadows and decisions: median 151 ns per request; fixed cache median 57755 req/s, p50 1.0 us
```

With many threads (`native/blockcache_mt.c`: disk reads outside the lock, a block being read is never evicted and
other threads wait for it). The shadows can be updated under the cache lock (`one`), under their own lock
(`separate`), or batched per thread and applied when the shadow lock is free (`batched`). In this run every mode was
at least as fast as the fixed cache at every thread count (tuned hits more, so it reads the disk less), and batching
was the fastest at every count:

```
MULTI-THREADED LIVE BLOCK CACHE (4 traces, 5% cache, first 3M requests, disk reads outside the lock). Median over traces of req/s, and of tuned/fixed per trace.
  threads | fixed req/s |      one req/s  ratio | separate req/s  ratio |  batched req/s  ratio | hit fixed | hit tuned(sep)
        1 |       27464 |          28550  1.036 |          27964  1.016 |          28773  1.044 | 0.3355 | 0.3554
        2 |       45688 |          46683  1.018 |          46872  1.022 |          47058  1.027 | 0.3355 | 0.3554
        4 |       66830 |          68618  1.023 |          69274  1.033 |          69384  1.036 | 0.3355 | 0.3554
        8 |       89035 |          91784  1.028 |          91668  1.028 |          93632  1.050 | 0.3355 | 0.3554
       16 |      111006 |         114612  1.028 |         116066  1.043 |         116998  1.049 | 0.3355 | 0.3554
```

An earlier run with only the single-lock mode, on a faster disk, showed tuning 3 to 6% slower than the fixed cache at
8 and 16 threads, so with a fast enough device the single lock does cost throughput; batching the shadow updates is
the fix:

```
MULTI-THREADED LIVE BLOCK CACHE (4 traces, 5% cache, first 3M requests, one lock, disk reads outside it). Median over traces.
  threads | fixed req/s | tuned req/s | tuned/fixed | fixed p99 us | tuned p99 us | hit fixed | hit tuned
        1 |       35354 |       35402 |       1.010 |          158 |          158 | 0.3355 | 0.3554
        2 |       56616 |       56246 |       0.993 |          185 |          185 | 0.3355 | 0.3554
        4 |       85711 |       85305 |       1.000 |          224 |          262 | 0.3355 | 0.3554
        8 |      130258 |      118525 |       0.939 |          316 |          371 | 0.3355 | 0.3554
       16 |      160680 |      151424 |       0.967 |          524 |          524 | 0.3355 | 0.3554
```

```
python -u scripts/blockcache_eval.py --backing /home/claude/backing.bin --nreq 3000000
python -u scripts/blockcache_mt_eval.py --backing /home/claude/backing.bin
```

## Real object sizes and byte hit ratio (`native/s3fifo_bytes.c`, `scripts/bytes_eval.py`)

A byte-size version of our S3-FIFO with in-place tuning (`native/s3fifo_bytes.c`), checked against libCacheSim's
S3-FIFO with object sizes through a small reference runner (`native/lcs_bytes.c`). Caches are 1, 5 and 10% of the
unique bytes in the replayed part. The tuner's settings are the ones frozen for unit sizes (15-setting grid, EWMA
0.3, margin 0); the shadows compare either request hit ratio (`adapt_req`) or byte hit ratio (`adapt_byte`).
Gains are over our S3-FIFO(0.1,2) in % of ARC's misses, for request misses and for byte misses.

```
REAL OBJECT SIZES, beyond traces: gain over our S3-FIFO(0.1,2) in % of ARC's misses (request misses | byte misses), windows 2..n, mean [95% CI] | better/worse
  cache 1% of unique bytes (26 traces); our S3-FIFO vs libCacheSim byte hit ratio: median diff 0.000, max 0.000 points
    ARC         request -0.81 [-4.37, +4.20] 3/23  |  byte -1.30 [-5.33, +4.14] 4/22
    adapt_req   request +2.64 [+0.12, +6.17] 15/6  |  byte +1.96 [-1.07, +6.03] 13/8
    adapt_byte  request +2.49 [-0.05, +6.00] 16/5  |  byte +2.77 [+0.06, +6.67] 17/4
  cache 5% of unique bytes (26 traces); our S3-FIFO vs libCacheSim byte hit ratio: median diff 0.000, max 0.000 points
    ARC         request -1.90 [-3.93, +0.83] 4/22  |  byte -2.49 [-4.88, +0.63] 5/21
    adapt_req   request +1.23 [-0.37, +3.50] 14/7  |  byte +1.19 [-0.44, +3.70] 14/7
    adapt_byte  request +1.48 [+0.15, +3.59] 15/6  |  byte +1.68 [+0.25, +4.03] 17/4
  cache 10% of unique bytes (26 traces); our S3-FIFO vs libCacheSim byte hit ratio: median diff 0.000, max 0.000 points
    ARC         request -1.83 [-3.33, -0.25] 5/18  |  byte -2.42 [-4.27, -0.33] 5/18
    adapt_req   request +1.11 [+0.18, +2.20] 17/4  |  byte +1.18 [-0.01, +2.67] 16/5
    adapt_byte  request +1.20 [+0.42, +2.18] 18/3  |  byte +1.56 [+0.46, +3.00] 17/4
```

Reproduce:

```
bash native/build.sh master
python -u scripts/bytes_eval.py --set beyond --shard 0/2   # and --shard 1/2
python scripts/bytes_eval.py --summary --set beyond
```

55 more non-block traces (the 36 larger Twitter clusters, 3 metaKV, 1 wiki, 1 tencentPhoto and 14 traces from the
2026 Alibaba "thinkahead" set), picked by rule in `results/real/more_traces_manifest.csv` before download
(`python scripts/fetch_more_traces.py --list --download`, then `python -u scripts/bytes_eval.py --set more`):

```
REAL OBJECT SIZES, more traces: gain over our S3-FIFO(0.1,2) in % of ARC's misses (request misses | byte misses), windows 2..n, mean [95% CI] | better/worse
  cache 1% of unique bytes (55 traces); our S3-FIFO vs libCacheSim byte hit ratio: median diff 0.000, max 0.000 points
    ARC         request -3.71 [-6.76, -0.41] 19/36  |  byte +0.57 [-6.85, +11.98] 20/35
    adapt_req   request +2.26 [+0.96, +4.41] 47/7  |  byte +1.71 [-0.89, +5.19] 42/12
    adapt_byte  request +2.08 [+0.75, +4.23] 40/14  |  byte +2.70 [+0.68, +5.98] 42/12
  cache 5% of unique bytes (55 traces); our S3-FIFO vs libCacheSim byte hit ratio: median diff 0.000, max 0.000 points
    ARC         request -5.45 [-7.37, -3.59] 17/37  |  byte -7.36 [-9.60, -5.11] 16/38
    adapt_req   request +1.04 [+0.50, +1.60] 43/10  |  byte +0.91 [+0.24, +1.57] 41/13
    adapt_byte  request +1.02 [+0.53, +1.52] 41/12  |  byte +1.04 [+0.44, +1.67] 42/12
  cache 10% of unique bytes (55 traces); our S3-FIFO vs libCacheSim byte hit ratio: median diff 0.000, max 0.000 points
    ARC         request -5.36 [-7.31, -3.48] 16/38  |  byte -7.12 [-9.28, -5.00] 15/39
    adapt_req   request +0.75 [-0.03, +1.41] 46/8  |  byte +0.72 [-0.19, +1.50] 43/11
    adapt_byte  request +0.69 [-0.12, +1.36] 43/11  |  byte +0.85 [-0.07, +1.62] 46/8
```

The 92 new block traces with their real request sizes (caches in bytes):

```
REAL OBJECT SIZES, new traces: gain over our S3-FIFO(0.1,2) in % of ARC's misses (request misses | byte misses), windows 2..n, mean [95% CI] | better/worse
  cache 1% of unique bytes (92 traces); our S3-FIFO vs libCacheSim byte hit ratio: median diff 0.000, max 0.000 points
    ARC         request -5.20 [-6.46, -4.09] 9/83  |  byte -3.42 [-4.31, -2.56] 13/79
    adapt_req   request +0.47 [-0.13, +0.96] 72/20  |  byte +0.39 [+0.05, +0.72] 64/28
    adapt_byte  request +0.32 [-0.28, +0.81] 68/24  |  byte +0.46 [+0.16, +0.77] 67/25
  cache 5% of unique bytes (92 traces); our S3-FIFO vs libCacheSim byte hit ratio: median diff 0.000, max 0.000 points
    ARC         request -5.69 [-6.92, -4.55] 13/79  |  byte -3.72 [-4.70, -2.80] 13/79
    adapt_req   request +1.38 [+0.96, +1.82] 74/18  |  byte +0.94 [+0.38, +1.64] 58/34
    adapt_byte  request +0.92 [+0.52, +1.36] 65/27  |  byte +1.28 [+0.71, +2.00] 70/22
  cache 10% of unique bytes (92 traces); our S3-FIFO vs libCacheSim byte hit ratio: median diff 0.000, max 0.000 points
    ARC         request -5.65 [-6.86, -4.46] 16/76  |  byte -4.18 [-5.31, -3.09] 19/73
    adapt_req   request +1.77 [+1.19, +2.41] 75/17  |  byte +1.57 [+0.82, +2.36] 68/24
    adapt_byte  request +1.32 [+0.75, +1.95] 72/20  |  byte +1.65 [+0.93, +2.43] 63/29
```

## Admission control for S3-FIFO (`native/admit_s3fifo.c`, `scripts/admit_eval.py`)

A block missing for the first time is admitted with probability p (by a hash of its ID); otherwise its ID goes into a
history FIFO of h x cache IDs and it is admitted if requested again while there. The fixed filter (p = 0, h = 4) is
badly harmful on these traces; tuned in place together with S3-FIFO's settings (15 x 4 = 60 shadows), the filter is
switched on in 7 to 17% of decisions and adds a little at a 1% cache and nothing at larger ones. S3-FIFO's small
queue already does most of an admission filter's work.

```
ADMISSION CONTROL FOR S3-FIFO, new traces. % of ARC's misses, windows 2..n: mean [95% CI] | better/worse
  cache 1% (90 traces)
    fixed filter vs default S3-FIFO        -7.65 [-9.44, -5.96] | 14/76
    tuned S3-FIFO + filter vs default      +1.25 [+0.81, +1.76] | 71/19
    tuned S3-FIFO (no filter) vs default   +0.92 [+0.59, +1.33] | 72/18
    tuned + filter vs tuned (no filter)    +0.33 [+0.10, +0.64] | 39/34
    filter switched on in 17% of decisions
  cache 5% (91 traces)
    fixed filter vs default S3-FIFO        -10.18 [-12.18, -8.24] | 9/82
    tuned S3-FIFO + filter vs default      +2.17 [+1.42, +3.00] | 62/29
    tuned S3-FIFO (no filter) vs default   +2.10 [+1.40, +2.88] | 65/26
    tuned + filter vs tuned (no filter)    +0.07 [-0.04, +0.21] | 31/29
    filter switched on in 10% of decisions
  cache 10% (91 traces)
    fixed filter vs default S3-FIFO        -13.52 [-15.73, -11.36] | 4/87
    tuned S3-FIFO + filter vs default      +1.79 [+1.12, +2.57] | 61/30
    tuned S3-FIFO (no filter) vs default   +1.84 [+1.18, +2.61] | 65/26
    tuned + filter vs tuned (no filter)    -0.05 [-0.14, +0.04] | 21/21
    filter switched on in 7% of decisions
```

Reproduce: `python -u scripts/admit_eval.py --shard 0/2` (and 1/2), then `python scripts/admit_eval.py --summary`

## A persistence model of online re-tuning (`scripts/persistence_bound.py`)

Let L_w be the hindsight per-window lead (the best setting in window w minus the default) and suppose the lead of
window w's winner one window later is rho x L_w plus zero-mean noise, rho being the lead persistence used throughout.
A causal rule then cannot expect more than rho x E[L_w] per window, and following the winner gets that, less the cost
of each change. So the expected online gain is about rho x G_free - c x (number of changes), where G_free is the gain
of free switching with hindsight and c the cost of one change. In-place changes cost almost nothing (c ~ 0); a
whole-policy switch costs warm-up.

Measured per trace on the new traces, rho x G_free predicts what in-place tuning achieves on the live cache almost
exactly (Pearson 0.93 to 0.98, slope through zero 1.01 to 1.04), and the same model with a fitted cost per switch
explains whole-policy switching (cost 0.22, 0.35 and 0.60% of ARC's misses per switch at 1, 5 and 10%, growing with
the cache as warm-up should). In-place tuning reaches 90 to 95% of what persistence allows; the hindsight gain lost to
imperfect persistence is 24, 30 and 43%. ("Bound" holds in expectation under the model; on single traces the
achieved gain is sometimes a little above it.)

```
PERSISTENCE BOUND FOR IN-PLACE RE-TUNING, new traces, 15 S3-FIFO settings. % of ARC's misses, windows 2..n.
  G_free: hindsight best setting per window | rho: lead persistence | bound: rho x G_free | FTL: follow the leader on
  the fixed settings' rates | achieved: in-place tuning on the live cache
  cache 1% (92 traces): mean G_free 1.30, rho median 0.59, bound 0.98, FTL 1.02, achieved 0.93
    bound vs achieved per trace: Spearman +0.89 (p 9e-33), Pearson +0.98, slope through 0 1.01; G_free alone vs achieved: Spearman +0.86
    achieved above the bound on 33 traces; share of the hindsight gain lost to imperfect persistence: 24%
  cache 5% (92 traces): mean G_free 3.20, rho median 0.55, bound 2.24, FTL 2.32, achieved 2.14
    bound vs achieved per trace: Spearman +0.89 (p 3e-32), Pearson +0.97, slope through 0 1.01; G_free alone vs achieved: Spearman +0.78
    achieved above the bound on 37 traces; share of the hindsight gain lost to imperfect persistence: 30%
  cache 10% (92 traces): mean G_free 3.65, rho median 0.34, bound 2.07, FTL 2.21, achieved 1.86
    bound vs achieved per trace: Spearman +0.82 (p 9e-24), Pearson +0.93, slope through 0 1.04; G_free alone vs achieved: Spearman +0.69
    achieved above the bound on 30 traces; share of the hindsight gain lost to imperfect persistence: 43%
  all sizes: bound vs achieved Spearman +0.86 (p 2e-80)
  WHOLE-POLICY SWITCHING (17 candidates, persistence rule), same model with a cost per switch:
    cache 1% (91 traces): bound 1.35, achieved 0.81, switches/trace 0.6; bound vs achieved Spearman +0.59; fit achieved = 0.82 x bound - 0.22 x switches, Pearson +0.93
    cache 5% (92 traces): bound 2.77, achieved 1.80, switches/trace 1.5; bound vs achieved Spearman +0.72; fit achieved = 0.90 x bound - 0.35 x switches, Pearson +0.83
    cache 10% (92 traces): bound 2.90, achieved 0.94, switches/trace 1.6; bound vs achieved Spearman +0.59; fit achieved = 0.73 x bound - 0.60 x switches, Pearson +0.73
```

Reproduce: `python scripts/persistence_bound.py`

## The persistence model on 2Q and W-TinyLFU tuning (`scripts/static_all_eval.py`, `scripts/persistence_bound_families.py`)

Does the model above hold beyond S3-FIFO? For every new trace and cache size we replay every fixed setting of our 2Q
(18 settings of Kin x Kout) and our W-TinyLFU (9 window sizes) in one pass (`--static-all`; the default setting's
rates match the fixed runs of the earlier sections exactly), compute G_free, rho and the bound rho x G_free, and compare
it with what in-place tuning of that family achieved on the live cache (the shadows vs fixed runs above).

```
PERSISTENCE BOUND ON 2Q AND W-TINYLFU TUNING, new traces. % of ARC's misses, windows 2..n.
  G_free: hindsight best setting per window | best single setting: one fixed setting picked in hindsight |
  bound: rho x G_free | FTL: follow the leader on fixed rates | achieved: in-place tuning on the live cache
  2Q (18 settings, default 0.25,0.5); max |fixed from this pass - fixed in the live run| = 0
    cache 1% (90 traces): G_free 2.43, best single setting 2.16, rho median 0.78, bound 1.89, FTL 2.02, achieved 1.87
      bound vs achieved: Pearson +0.98, Spearman +0.88, slope through 0 1.01; achieved - bound mean -0.02 [-0.20, +0.14]; achieved / bound 99%; lost to imperfect persistence 22%
    cache 5% (91 traces): G_free 4.70, best single setting 3.81, rho median 0.66, bound 3.18, FTL 3.47, achieved 3.24
      bound vs achieved: Pearson +0.98, Spearman +0.91, slope through 0 0.99; achieved - bound mean +0.06 [-0.16, +0.31]; achieved / bound 102%; lost to imperfect persistence 32%
    cache 10% (91 traces): G_free 4.41, best single setting 3.24, rho median 0.50, bound 2.43, FTL 2.80, achieved 1.97
      bound vs achieved: Pearson +0.92, Spearman +0.78, slope through 0 0.93; achieved - bound mean -0.46 [-0.79, -0.12]; achieved / bound 81%; lost to imperfect persistence 45%
  W-TinyLFU (9 settings, default 0.01); max |fixed from this pass - fixed in the live run| = 0
    cache 1% (90 traces): G_free 4.66, best single setting 4.33, rho median 0.82, bound 4.06, FTL 4.27, achieved 4.11
      bound vs achieved: Pearson +0.98, Spearman +0.95, slope through 0 1.01; achieved - bound mean +0.05 [-0.14, +0.21]; achieved / bound 101%; lost to imperfect persistence 13%
    cache 5% (91 traces): G_free 6.64, best single setting 5.57, rho median 0.50, bound 4.72, FTL 5.10, achieved 4.97
      bound vs achieved: Pearson +0.92, Spearman +0.86, slope through 0 1.07; achieved - bound mean +0.25 [-0.45, +1.02]; achieved / bound 105%; lost to imperfect persistence 29%
    cache 10% (91 traces): G_free 8.42, best single setting 6.82, rho median 0.35, bound 5.55, FTL 6.18, achieved 5.69
      bound vs achieved: Pearson +0.96, Spearman +0.84, slope through 0 1.14; achieved - bound mean +0.14 [-0.55, +0.98]; achieved / bound 103%; lost to imperfect persistence 34%
```

The bound predicts the per-trace gain of in-place tuning for both families about as well as for S3-FIFO: Pearson 0.92
to 0.98, slope through 0 between 0.93 and 1.14, and the mean achieved gain within 5% of the bound in five of six cases.
The exception is 2Q at a 10% cache, where tuning gets 81% of the bound ([-0.79, -0.12] below it). Changing Kin and
Kout on a large live 2Q cache moves many blocks between queues, so those changes may not be free; we have not tested
this. As for S3-FIFO, the share of the hindsight gain lost to imperfect persistence grows with cache size (13 to 22% at
1%, 29 to 45% at 10%), and persistence, not the choice of rule, sets how much of the hindsight gain online tuning
can get.

```
python -u scripts/static_all_eval.py --family 2q   # optionally a second worker with --reverse
python -u scripts/static_all_eval.py --family wt
python scripts/persistence_bound_families.py
```

## Tuning within a family plus rare family switches (`native/multifamily.c`, `scripts/multifamily_eval.py`)

Picking, per trace and in hindsight, the best of in-place-tuned S3-FIFO, 2Q and W-TinyLFU would gain +1.45 / +3.38 /
+3.14% of ARC's misses on the new traces, against +0.92 / +2.10 / +1.84% for in-place S3-FIFO alone. The multi-family
controller tries to reach that online: 42 shadows cover all three families' settings, the live cache tunes in place
within its family, and it changes family (carrying its blocks over, least valuable first) only as a switch rule
allows. The rule was chosen per cache size on the study traces and frozen.

```
MULTI-FAMILY CONTROLLER, tune (study traces). Gain over static S3-FIFO, % of ARC's misses, windows 2..n: mean [95% CI] | better/worse | losses>1% | family switches per trace
  cache 1% (33 traces), frozen rule: commit4
    never       +1.22 [+0.68, +1.82] | 27/6 | 0 | 0.00
    commit1     +1.48 [+0.68, +2.33] | 26/7 | 1 | 0.36
    commit2     +1.49 [+0.66, +2.36] | 24/9 | 1 | 0.42
    commit4     +1.65 [+0.88, +2.49] | 25/8 | 0 | 0.45 <- frozen
    margin0.5   +1.56 [+0.80, +2.39] | 25/8 | 1 | 0.64
    margin1     +1.45 [+0.81, +2.17] | 27/6 | 0 | 0.27
    margin2     +1.29 [+0.76, +1.88] | 28/5 | 0 | 0.06
    persist0.5  +1.54 [+0.76, +2.37] | 26/7 | 1 | 0.48
    persist1    +1.40 [+0.79, +2.10] | 28/5 | 0 | 0.18
  cache 5% (33 traces), frozen rule: margin2
    never       +1.53 [+0.71, +2.46] | 29/4 | 1 | 0.00
    commit1     +0.82 [+0.08, +1.60] | 24/9 | 4 | 0.36
    commit2     +1.21 [+0.20, +2.16] | 28/5 | 4 | 0.33
    commit4     +1.59 [+0.53, +2.71] | 27/6 | 2 | 0.27
    margin0.5   +1.31 [+0.23, +2.47] | 25/8 | 6 | 1.21
    margin1     +1.39 [+0.38, +2.46] | 26/7 | 4 | 0.58
    margin2     +1.60 [+0.75, +2.56] | 29/4 | 1 | 0.12 <- frozen
    persist0.5  +1.44 [+0.32, +2.55] | 26/7 | 3 | 0.58
    persist1    +1.40 [+0.34, +2.47] | 28/5 | 2 | 0.27
  cache 10% (33 traces), frozen rule: never
    never       +0.77 [+0.02, +1.45] | 22/11 | 5 | 0.00 <- frozen
    commit1     -0.10 [-1.30, +1.01] | 18/15 | 10 | 0.30
    commit2     +0.10 [-0.85, +0.95] | 20/13 | 6 | 0.39
    commit4     +0.56 [-0.28, +1.32] | 21/12 | 6 | 0.21
    margin0.5   -0.58 [-2.02, +0.66] | 16/17 | 9 | 1.45
    margin1     -0.17 [-1.47, +0.95] | 19/14 | 8 | 1.03
    margin2     +0.46 [-0.54, +1.30] | 22/11 | 6 | 0.30
    persist0.5  -0.18 [-1.44, +0.93] | 18/15 | 9 | 0.61
    persist1    +0.07 [-1.12, +1.10] | 19/14 | 7 | 0.27
```

New traces:

```
MULTI-FAMILY CONTROLLER, test (new traces). Gain over static S3-FIFO, % of ARC's misses, windows 2..n: mean [95% CI] | better/worse | losses>1% | family switches per trace
  cache 1% (90 traces), frozen rule: commit4
    never       +0.92 [+0.59, +1.33] | 72/18 | 0 | 0.00
    commit1     +0.87 [+0.50, +1.32] | 66/24 | 2 | 0.28
    commit2     +0.99 [+0.61, +1.45] | 68/22 | 1 | 0.27
    commit4     +1.08 [+0.66, +1.57] | 66/24 | 1 | 0.37 <- frozen
    margin0.5   +1.17 [+0.74, +1.67] | 68/22 | 0 | 0.43
    margin1     +1.08 [+0.70, +1.54] | 70/20 | 0 | 0.21
    margin2     +1.04 [+0.68, +1.48] | 72/18 | 0 | 0.07
    persist0.5  +1.14 [+0.74, +1.62] | 70/20 | 0 | 0.39
    persist1    +1.03 [+0.66, +1.47] | 71/19 | 0 | 0.17
  cache 5% (91 traces), frozen rule: margin2
    never       +2.09 [+1.40, +2.85] | 65/26 | 3 | 0.00
    commit1     +1.67 [+0.81, +2.61] | 59/32 | 9 | 0.35
    commit2     +1.79 [+0.96, +2.74] | 58/33 | 9 | 0.35
    commit4     +2.34 [+1.55, +3.21] | 68/23 | 6 | 0.45
    margin0.5   +2.07 [+1.16, +3.05] | 59/32 | 7 | 0.78
    margin1     +2.20 [+1.39, +3.11] | 66/25 | 5 | 0.40
    margin2     +2.24 [+1.48, +3.10] | 65/26 | 3 | 0.18 <- frozen
    persist0.5  +2.24 [+1.43, +3.17] | 66/25 | 5 | 0.56
    persist1    +2.20 [+1.42, +3.11] | 64/27 | 5 | 0.29
  cache 10% (91 traces), frozen rule: never
    never       +1.82 [+1.16, +2.59] | 65/26 | 4 | 0.00 <- frozen
    commit1     +1.31 [+0.47, +2.21] | 59/32 | 10 | 0.25
    commit2     +1.42 [+0.55, +2.36] | 59/32 | 13 | 0.27
    commit4     +1.76 [+0.89, +2.71] | 61/30 | 8 | 0.34
    margin0.5   +1.69 [+0.86, +2.62] | 54/37 | 15 | 1.01
    margin1     +1.79 [+1.02, +2.67] | 58/33 | 8 | 0.54
    margin2     +1.90 [+1.21, +2.70] | 65/26 | 4 | 0.15
    persist0.5  +1.85 [+1.06, +2.74] | 59/32 | 8 | 0.57
    persist1    +1.85 [+1.12, +2.70] | 61/30 | 3 | 0.27
```

The frozen rules add +0.16 (1%, p = 0.28) and +0.15 (5%, p = 0.18) over in-place S3-FIFO and nothing at 10%, so
almost none of the hindsight headroom is reachable by switching families online, even with the contents carried
over. Which family is best does not stay put long enough to act on.

Reproduce:

```
python -u scripts/multifamily_eval.py --phase tune --shard 0/2   # and 1/2
python scripts/multifamily_eval.py --phase tune --summary
python -u scripts/multifamily_eval.py --phase test --shard 0/2   # and 1/2
python scripts/multifamily_eval.py --phase test --summary
```

## In-place tuning on a third policy: 2Q's Kin and Kout (`native/adaptive_2q.c`, `scripts/twoq_eval.py`)

Our 2Q (A1in FIFO of Kin x cache, A1out ghost of Kout x cache IDs, Am LRU) matches libCacheSim's TwoQ exactly at the
paper's defaults (Kin 0.25, Kout 0.5) on the traces we checked. `--shadows` tunes both in place from 18 miniature
shadows (Kin 0.01..0.6 x Kout 0.25, 0.5, 1.0) with the settings frozen for S3-FIFO.

```
IN-PLACE TUNING OF 2Q's KIN AND KOUT, new traces. % of ARC's misses, windows 2..n: mean [95% CI] | better/worse
  cache 1% (90 traces)
    shadows vs fixed 2Q                    +1.87 [+1.21, +2.90] | 88/2
    fixed 2Q vs default S3-FIFO            -1.01 [-1.73, -0.43] | 29/61
    shadows 2Q vs default S3-FIFO          +0.87 [+0.46, +1.35] | 59/31
    in-place S3-FIFO vs default S3-FIFO    +0.92 [+0.59, +1.33] | 72/18
    chosen by the shadows: Kin median 0.1 (0.25 in 21% of decisions), Kout 1.0 in 89%
  cache 5% (91 traces)
    shadows vs fixed 2Q                    +3.24 [+2.25, +4.60] | 83/8
    fixed 2Q vs default S3-FIFO            -1.24 [-2.37, -0.22] | 31/60
    shadows 2Q vs default S3-FIFO          +2.00 [+0.88, +3.14] | 61/30
    in-place S3-FIFO vs default S3-FIFO    +2.10 [+1.40, +2.88] | 65/26
    chosen by the shadows: Kin median 0.05 (0.25 in 10% of decisions), Kout 1.0 in 74%
  cache 10% (91 traces)
    shadows vs fixed 2Q                    +1.97 [+1.18, +2.92] | 74/17
    fixed 2Q vs default S3-FIFO            -1.16 [-2.14, -0.12] | 29/62
    shadows 2Q vs default S3-FIFO          +0.81 [-0.34, +2.03] | 42/49
    in-place S3-FIFO vs default S3-FIFO    +1.84 [+1.18, +2.61] | 65/26
    chosen by the shadows: Kin median 0.05 (0.25 in 19% of decisions), Kout 1.0 in 66%
```

Reproduce:

```
python -u scripts/twoq_eval.py --shard 0/2   # and --shard 1/2
python scripts/twoq_eval.py --summary
```

## In-place tuning on a second policy: W-TinyLFU's window (`native/adaptive_wtinylfu.c`, `scripts/wtinylfu_eval.py`)

Our W-TinyLFU (window LRU, main SLRU with an 80% protected segment, 4-row count-min sketch with 4-bit counters halved
every 10 x cache increments, frequency-based admission into the main cache) lets the window size change while it
runs. It differs from libCacheSim's W-TinyLFU in sketch details; both sides of each comparison below use ours.
`--shadows` tunes the window in place from 9 miniature shadows (0.5% to 80%) with the settings frozen for S3-FIFO;
`--climb` is Caffeine's hill climber, which tries changes on the live cache and watches its hit rate.

```
IN-PLACE TUNING OF W-TINYLFU'S WINDOW, new traces. % of ARC's misses, windows 2..n: mean [95% CI] | better/worse
  cache 1% (90 traces)
    shadows vs fixed W-TinyLFU             +4.11 [+3.13, +5.16] | 76/14
    climb vs fixed W-TinyLFU               +2.48 [+1.60, +3.40] | 58/32
    fixed W-TinyLFU vs default S3-FIFO     -4.20 [-5.24, -3.15] | 9/81
    shadows W-TinyLFU vs default S3-FIFO   -0.09 [-0.71, +0.56] | 32/58
    in-place S3-FIFO vs default S3-FIFO    +0.92 [+0.59, +1.34] | 72/18
    windows chosen by the shadows: median 0.2, at 1% or less in 12% of decisions, at 20% or more in 55%
  cache 5% (91 traces)
    shadows vs fixed W-TinyLFU             +4.97 [+3.26, +6.98] | 71/19
    climb vs fixed W-TinyLFU               +1.38 [+0.29, +2.60] | 56/35
    fixed W-TinyLFU vs default S3-FIFO     -5.09 [-7.14, -3.17] | 21/70
    shadows W-TinyLFU vs default S3-FIFO   -0.12 [-1.27, +1.05] | 42/49
    in-place S3-FIFO vs default S3-FIFO    +2.10 [+1.41, +2.89] | 65/26
    windows chosen by the shadows: median 0.1, at 1% or less in 20% of decisions, at 20% or more in 42%
  cache 10% (91 traces)
    shadows vs fixed W-TinyLFU             +5.69 [+3.50, +8.21] | 57/34
    climb vs fixed W-TinyLFU               +2.42 [+1.02, +4.00] | 51/40
    fixed W-TinyLFU vs default S3-FIFO     -6.53 [-8.68, -4.50] | 20/71
    shadows W-TinyLFU vs default S3-FIFO   -0.83 [-2.04, +0.42] | 39/52
    in-place S3-FIFO vs default S3-FIFO    +1.84 [+1.16, +2.59] | 65/26
    windows chosen by the shadows: median 0.1, at 1% or less in 24% of decisions, at 20% or more in 48%
```

Reproduce:

```
bash native/build.sh master
python -u scripts/wtinylfu_eval.py --shard 0/2   # and --shard 1/2
python scripts/wtinylfu_eval.py --summary
```

## Decision window length with `--compat 7`

`scripts/adaptive_window.py` re-run with the libCacheSim-compatible S3-FIFO (`S3_COMPAT=7`). With it, windows
shorter than 500k add little; 1M windows lose part of the gain. (The first version showed a larger benefit from
short windows at a 10% cache: 2.23 vs 1.79.)

```
IN-PLACE TUNING, DECISION WINDOW LENGTH (92 new traces, wide grid, settings frozen for 500k). Gain over static S3-FIFO over requests 1M..end, % of ARC's misses, mean [95% CI] | better/worse
  cache 1% (92 traces)
    window  125k  +1.00% [+0.68, +1.39] | 76/16
    window  250k  +1.00% [+0.67, +1.40] | 75/17
    window  500k  +0.96% [+0.63, +1.35] | 74/18
    window 1000k  +0.71% [+0.32, +1.16] | 60/32
  cache 5% (92 traces)
    window  125k  +2.21% [+1.53, +2.98] | 68/24
    window  250k  +2.20% [+1.50, +2.98] | 70/22
    window  500k  +2.21% [+1.50, +2.99] | 68/24
    window 1000k  +1.91% [+1.15, +2.76] | 64/28
  cache 10% (92 traces)
    window  125k  +2.07% [+1.39, +2.87] | 63/29
    window  250k  +2.03% [+1.34, +2.82] | 66/26
    window  500k  +1.93% [+1.24, +2.72] | 63/29
    window 1000k  +1.54% [+0.71, +2.42] | 61/31
```

## Early lead persistence as a gate for whole-policy switching (`scripts/early_persistence.py`)

Persistence measured on the first 6 windows (3M requests) of each trace, from the 17 candidates' per-window rates,
against the persistence rule's gain on windows 7..n. The gate allows switching only above a threshold picked on
the study traces (only 24-25 of them have more than 8 windows).

```
EARLY PERSISTENCE (first 6 windows) AS A GATE FOR WHOLE-POLICY SWITCHING. Persistence rule's gain over default S3-FIFO on windows 7..n, % of ARC's misses. Threshold picked on the study traces, applied to the new ones.
  cache 1%: study 25 traces, new 82 traces; early persistence vs later gain on new: rho +0.27 (p 0.015)
    threshold +0.31 (switching allowed on 45 of 82 new traces)
    always switch +0.93% [+0.39, +1.57] | losses > 1%: 2
    gated         +0.78% [+0.27, +1.43] | losses > 1%: 2
  cache 5%: study 24 traces, new 83 traces; early persistence vs later gain on new: rho +0.57 (p 2.1e-08)
    threshold +0.53 (switching allowed on 28 of 83 new traces)
    always switch +2.10% [+1.08, +3.19] | losses > 1%: 10
    gated         +1.88% [+1.02, +2.86] | losses > 1%: 2
  cache 10%: study 24 traces, new 83 traces; early persistence vs later gain on new: rho +0.48 (p 4e-06)
    threshold -0.11 (switching allowed on 62 of 83 new traces)
    always switch +1.19% [+0.01, +2.49] | losses > 1%: 18
    gated         +1.62% [+0.55, +2.81] | losses > 1%: 11
```

Reproduce:

```
S3_COMPAT=7 python scripts/adaptive_window.py --out results/lcs   # a copy of results/real; outputs copied back with _lcs
python scripts/early_persistence.py
```

## Predicting from the start of a trace whether switching will pay (`scripts/persistence_prediction.py`)

Early lead persistence against cheap workload features (`native/trace_features.c`, one pass over the first 3M
requests: unique ratio, one-hit share, popularity skew, sequential share, first-access share, overlap between
consecutive windows, reuse-gap histogram and how these move between windows), with a gradient-boosted model.
The behavioural signal predicts best on its own; the model on features plus early persistence is most useful as a
gate, cutting large losses without lowering the mean. Needs the study traces (`python scripts/fetch_study_traces.py`).

```
PREDICTING WHETHER SWITCHING PAYS, from the first 6 windows. 321 trace-size pairs (108 traces). Target: persistence rule's gain on windows 7..n, % of ARC's misses.
  A. leave-one-source-out, Spearman rho between predicted and actual gain:
    early persistence  1% +0.34 (p 0.00041)  5% +0.56 (p 4e-10)  10% +0.50 (p 5.4e-08)  | all +0.47
    features           1% +0.09 (p 0.37)  5% +0.31 (p 0.0013)  10% +0.17 (p 0.087)  | all +0.19
    features + early   1% +0.19 (p 0.049)  5% +0.46 (p 7.3e-07)  10% +0.30 (p 0.0016)  | all +0.33
  B. trained on the study traces (73 pairs), switching allowed on new traces where the predicted gain > 0:
    features           1%: allowed on 69/82 | gated +0.85 [+0.31, +1.49] losses>1% 2 | always +0.93 losses>1% 2
    features           5%: allowed on 67/83 | gated +2.12 [+1.11, +3.21] losses>1% 6 | always +2.10 losses>1% 10
    features           10%: allowed on 29/83 | gated +0.64 [+0.13, +1.21] losses>1% 3 | always +1.19 losses>1% 18
    features + early   1%: allowed on 66/82 | gated +0.92 [+0.39, +1.57] losses>1% 2 | always +0.93 losses>1% 2
    features + early   5%: allowed on 59/83 | gated +2.07 [+1.19, +3.07] losses>1% 4 | always +2.10 losses>1% 10
    features + early   10%: allowed on 32/83 | gated +1.19 [+0.53, +1.96] losses>1% 5 | always +1.19 losses>1% 18
  most used inputs (all data): early 0.29, gap17 0.07, sd_overlap_prev 0.07, gap5 0.06, size 0.06, overlap_prev 0.06
```

## Gating the hybrid with the early prediction (`scripts/gated_hybrid.py`)

Per trace, after the first 6 windows: run the hybrid (in-place tuning plus family switches) if the model trained on
the study traces predicts that switching pays, otherwise in-place tuning alone. Scored on windows 7..n only. The gate
removes most of the hybrid's large losses, but the result is not clearly better than in-place tuning alone.

```
GATED HYBRID on the new traces (83 traces with all runs and more than 8 windows), windows 7..n. Gain over static S3-FIFO in % of ARC's misses: mean [95% CI] | losses over 1%
  cache 1% (82 traces; gate picks the hybrid on 66)
    in-place only  +1.09 [+0.68, +1.63] | 0
    hybrid always  +1.15 [+0.63, +1.78] | 0
    gated          +1.20 [+0.68, +1.83] | 0
  cache 5% (83 traces; gate picks the hybrid on 59)
    in-place only  +2.36 [+1.62, +3.18] | 1
    hybrid always  +2.08 [+1.12, +3.11] | 8
    gated          +2.30 [+1.45, +3.25] | 6
  cache 10% (83 traces; gate picks the hybrid on 32)
    in-place only  +2.18 [+1.37, +3.12] | 7
    hybrid always  +1.63 [+0.52, +2.87] | 15
    gated          +2.33 [+1.48, +3.31] | 7
```

Reproduce:

```
python scripts/fetch_study_traces.py
python scripts/persistence_prediction.py
python scripts/gated_hybrid.py
```

## Hill climbing instead of a fixed grid (`--climb`)

The 15-setting grid's edges are chosen often, so instead of a grid the climber keeps five shadows around the
live setting: (s, t), (2s, t), (s/2, t), (s, t-1) and (s, t+1), with s kept in [0.005, 0.6] and t in {1, 2, 3}.
At each window end it moves the live cache and all five shadows to the best neighbour if it leads the centre
(smoothed, no margin). Shadows are re-pointed in place, never rebuilt. The step (a factor of 2 in s) was fixed
before any run; smoothing and margin were tuned on the study traces with the same grid as before. All runs use
`--compat 7`.

```
ADAPTIVE S3-FIFO (tune phase). Gain over static S3-FIFO(0.1,2), same implementation, % of ARC's misses
  cache 1% (38 traces)
    a1_m0      +1.49% [+0.79, +2.33] | better/worse 27/11 | changes per trace 8.6
    a1_m0.5    +1.10% [+0.49, +1.80] | better/worse 17/7 | changes per trace 2.0
    a0.3_m0    +1.48% [+0.77, +2.31] | better/worse 27/11 | changes per trace 8.2
    a0.3_m0.5  +0.98% [+0.42, +1.64] | better/worse 16/4 | changes per trace 1.1
  cache 5% (38 traces)
    a1_m0      +1.22% [+0.49, +2.08] | better/worse 30/8 | changes per trace 8.9
    a1_m0.5    +0.84% [+0.28, +1.45] | better/worse 23/8 | changes per trace 2.8
    a0.3_m0    +1.22% [+0.49, +2.08] | better/worse 30/8 | changes per trace 8.8
    a0.3_m0.5  +0.67% [+0.26, +1.16] | better/worse 19/5 | changes per trace 1.3
  cache 10% (38 traces)
    a1_m0      +0.48% [-0.47, +1.28] | better/worse 28/10 | changes per trace 9.4
    a1_m0.5    +0.10% [-0.53, +0.61] | better/worse 21/13 | changes per trace 3.8
    a0.3_m0    +0.52% [-0.35, +1.29] | better/worse 29/9 | changes per trace 8.9
    a0.3_m0.5  +0.08% [-0.29, +0.41] | better/worse 16/6 | changes per trace 1.6
  frozen: {'0.01': {'alpha': 1.0, 'margin': 0.0}, '0.05': {'alpha': 1.0, 'margin': 0.0}, '0.1': {'alpha': 0.3, 'margin': 0.0}}
```

New traces:

```
ADAPTIVE S3-FIFO (test phase). Gain over static S3-FIFO(0.1,2), same implementation, % of ARC's misses
  cache 1% (92 traces)
    adaptive   +0.96% [+0.60, +1.38] | better/worse 72/20 | changes per trace 10.2
  cache 5% (92 traces)
    adaptive   +2.02% [+1.37, +2.74] | better/worse 70/22 | changes per trace 11.0
  cache 10% (92 traces)
    adaptive   +1.72% [+1.07, +2.48] | better/worse 67/25 | changes per trace 10.8
1%: climber minus grid +0.02 (Wilcoxon p 0.27), climber better on 40/92; s chosen: below 0.01 in 7% of windows, above 0.4 in 10%, median 0.1
5%: climber minus grid -0.12 (Wilcoxon p 0.17), climber better on 42/92; s chosen: below 0.01 in 7% of windows, above 0.4 in 7%, median 0.1
10%: climber minus grid -0.14 (Wilcoxon p 0.44), climber better on 43/92; s chosen: below 0.01 in 8% of windows, above 0.4 in 8%, median 0.1
```

It is as good as the grid (no paired difference is significant) with a third of the shadows, and cheaper:

```
S3-FIFO variants, 5% cache, 6 new traces, --compat 7: median ns per request | median peak MB
  fixed                   169 ns | 225 MB
  grid (15 shadows)       282 ns | 224 MB
  climber (5 shadows)     216 ns | 225 MB
```

## Decision window length: in-place tuning vs whole-policy switching

`scripts/switching_window.py` scores the persistence rule's runs with 250k, 500k and 1M windows over the same
requests (1M..end), like `scripts/adaptive_window.py` does for in-place tuning. For switching, window length
makes no consistent difference; for in-place tuning, shorter windows help at 5 and 10% caches.

```
Persistence rule (frozen settings) with different decision windows, new traces. Gain over default S3-FIFO
over requests 1M..end, % of ARC's misses over the same requests: mean [95% CI] | better/worse | switches
  cache 1%:  250k +0.68 [+0.10, +1.30] 31/19 sw 1.2  500k +0.83 [+0.40, +1.35] 29/11 sw 0.7  1000k +0.80 [+0.38, +1.33] 24/9 sw 0.5
  cache 5%:  250k +1.74 [+0.79, +2.81] 47/31 sw 2.5  500k +1.85 [+0.86, +2.91] 48/26 sw 1.5  1000k +1.55 [+0.68, +2.51] 39/19 sw 1.0
  cache 10%:  250k +1.17 [+0.24, +2.20] 46/33 sw 2.5  500k +0.96 [-0.03, +2.00] 41/28 sw 1.6  1000k +1.27 [+0.32, +2.31] 38/19 sw 1.0
```

## In-place tuning with `--compat 7` on the other trace sets

```
key-value, CDN and photo traces:
ADAPTIVE S3-FIFO (test phase). Gain over static S3-FIFO(0.1,2), same implementation, % of ARC's misses
  cache 1% (26 traces)
    adaptive   +2.00% [+0.23, +5.39] | better/worse 19/1 | changes per trace 3.8
  cache 5% (26 traces)
    adaptive   +1.23% [+0.40, +2.32] | better/worse 16/5 | changes per trace 4.2
  cache 10% (26 traces)
    adaptive   +1.00% [+0.45, +1.63] | better/worse 17/4 | changes per trace 3.8

40 extra CloudPhysics traces:
ADAPTIVE S3-FIFO (test phase). Gain over static S3-FIFO(0.1,2), same implementation, % of ARC's misses
  cache 1% (40 traces)
    adaptive   +0.35% [+0.16, +0.57] | better/worse 29/11 | changes per trace 3.4
  cache 5% (40 traces)
    adaptive   +0.76% [+0.27, +1.27] | better/worse 32/8 | changes per trace 3.8
  cache 10% (40 traces)
    adaptive   +1.29% [-0.01, +3.42] | better/worse 26/14 | changes per trace 4.0
```

Reproduce:

```
python scripts/adaptive_s3fifo_eval.py --phase tune --climb --compat 7 --out results/real
python scripts/adaptive_s3fifo_eval.py --phase test --climb --compat 7 --out results/real
python scripts/climb_cost.py
python scripts/switching_window.py
python scripts/adaptive_s3fifo_eval.py --phase test --wide --compat 7 --on beyond --out results/real
python scripts/adaptive_s3fifo_eval.py --phase test --wide --compat 7 --on cp_extra --out results/real
```

## In-place tuning: decision window length and a 32-setting grid

Shorter decision windows help in-place tuning, mostly at 10% caches. Rule settings stay frozen for 500k windows; gains are measured over requests 1M..end so all window lengths cover the same requests.

```
IN-PLACE TUNING, DECISION WINDOW LENGTH (92 new traces, wide grid, settings frozen for 500k). Gain over static S3-FIFO over requests 1M..end, % of ARC's misses, mean [95% CI] | better/worse
  cache 1% (92 traces)
    window  125k  +0.90% [+0.58, +1.30] | 73/19
    window  250k  +0.88% [+0.56, +1.29] | 69/23
    window  500k  +0.84% [+0.53, +1.25] | 71/21
    window 1000k  +0.65% [+0.27, +1.09] | 64/28
  cache 5% (92 traces)
    window  125k  +2.24% [+1.60, +2.96] | 80/12
    window  250k  +2.21% [+1.56, +2.94] | 78/14
    window  500k  +2.21% [+1.56, +2.94] | 77/15
    window 1000k  +1.81% [+1.10, +2.60] | 71/21
  cache 10% (92 traces)
    window  125k  +2.23% [+1.59, +2.97] | 76/16
    window  250k  +2.05% [+1.38, +2.81] | 71/21
    window  500k  +1.79% [+1.12, +2.54] | 64/28
    window 1000k  +1.21% [+0.45, +2.02] | 57/35
```

A wider grid (s in {0.005,0.01,0.02,0.05,0.1,0.2,0.4,0.6} x t in {1,2,3,4}), tuned on the study traces the same way (frozen: EWMA weight 0.3, margin 0 at every size). On the study traces it gave +0.85/+1.33/+0.58 against +1.50/+1.23/+0.67 for the 15-setting grid, so we kept the 15-setting grid as the main method. On the new traces:

```
ADAPTIVE S3-FIFO (test phase). Gain over static S3-FIFO(0.1,2), same implementation, % of ARC's misses
  cache 1% (92 traces)
    adaptive   +0.90% [+0.52, +1.35] | better/worse 70/22 | changes per trace 5.9
  cache 5% (92 traces)
    adaptive   +2.37% [+1.67, +3.14] | better/worse 81/11 | changes per trace 6.3
  cache 10% (92 traces)
    adaptive   +1.67% [+0.90, +2.47] | better/worse 71/21 | changes per trace 6.5
```

Reproduce:

```
python scripts/adaptive_window.py --out results/real
python scripts/adaptive_s3fifo_eval.py --phase tune --wider --out results/real
python scripts/adaptive_s3fifo_eval.py --phase test --wider --out results/real
```

## Earlier findings (synthetic and the small CloudPhysics sample)
1. **Synthetic, 8 held-out servers.** Adaptive detector (tuned on the 8 train servers only) matches
   the fixed one: precision 1.00, recall 0.97, mean delay 1,667 vs 1,757 accesses, and it is on for
   16.9% of accesses instead of 29.9%.
2. **The CloudPhysics sample cannot validate a shift detector.** It has 48,974 unique objects in
   113,872 requests, so most of it is cold start (share of first-ever accesses falls from 66% to 21%
   with no shift). Its overlap statistic has a MAD-based scale of 0.17 (synthetic: about 0.01), the lowest
   overlap anywhere is only 2.9 scale units below the median, and a namespace splice changes the
   overlap series by about 1 scale unit. The adaptive detector tuned on synthetic data picked
   z_start = 8, whose threshold is negative on this trace, so it never fires there. That is not
   evidence that it transfers. Real validation needs long MSR traces and splices of different servers.
3. **Real-data baselines (CloudPhysics sample, object-count caches).** Our ARC equals libCacheSim's
   ARC exactly (0.1725 / 0.1886 / 0.2272 at 1% / 5% / 10% of unique objects). ARC is the best online
   policy at 1% and 5%; S3-FIFO is best at 10% (0.2447). CACHEUS 0.1797 < ARC 0.1886 at 5%.
   Clairvoyant MIN reaches 0.2073 / 0.2968 / 0.3710. See `results/baselines/`.

## Known issues
* Per-window rates in `s3fifo_tuning_raw_f*.csv` and `switching_raw_f*.csv` come from differencing prefix runs.
  That is exact for deterministic policies but not for CACHEUS, LHD and LeCaR, which libCacheSim randomizes with
  no seed; use the `*_avg_*` files (randomized policies averaged over 5 continuous runs) and the `_avg` outputs.
  `window_sensitivity.py` and `size_aware.py` run every candidate continuously and were not affected.
* The oracle re-ranker (`shiftcache/policies/oracle.py`) is a greedy per-decision oracle, not a ceiling:
  `gbt[det]` beats `Oracle-X[det]` on all 8 synthetic held-out servers (docstring corrected).
* The detector-gated GBT gain (+2.50 points in transition windows, `results/full/experiment_ci.txt`)
  is on synthetic servers from one generator family. A model-free control (ARC acting like LRU
  while the gate is on) reaches +1.52, so the learned model's increment is about +0.98 points.

---

## Code overview: synthetic pipeline

Trace-driven block-cache simulator for the shift-aware controller project:
a shift detector that reads only the raw request stream, plus a learned
re-ranker that overrides ARC's eviction choice only while a shift is flagged.

### Layout
```
shiftcache/
  trace.py        MSR-Cambridge loader (4KB block splitting), synthetic + spliced traces w/ ground truth
                  synthetic segment kinds: zipf, scan, uniform, mix (hot zipf set + background scan)
  simulator.py    simulate(), per-window hit rates, ARC p trace, latency model, transition/steady split
  detector.py     ShiftDetector (reuse-gap histogram overlap vs reference windows, start/end triggers),
                  run_detector(), score_detection(), arc_adaptation_delay()
  models.py       FastLR, FastGBT: sklearn-trained, numpy inference (checked equal to sklearn)
  policies/
    basic.py      LRU, LFU (O(1), in-cache counts)
    arc.py        ARC (Megiddo & Modha); hooks: candidates(), choose_victim(); logs p + ghost hits
    belady.py     Belady MIN + next_use() (also the re-ranker label source)
    oracle.py     OracleTailARC (same-list tail) / OracleCrossListARC (T1+T2 tails)
    controlled.py ControlledARC: cross-list re-ranker, gating (off / always / mask / online detector),
                  training-data collection mode
scripts/
  run_baselines.py   LRU/LFU/ARC/Belady across cache sizes, CSV + per-window plots
  headroom.py        Belady gap + oracle re-ranker ceilings, transition vs steady
  demo_traces.py     synthetic spliced trace used before real data is in
  workloads.py       randomized multi-phase synthetic "servers" (TRAIN_SEEDS / TEST_SEEDS)
  detect_eval.py     RQ1 check: detector vs ARC p reaction time, per trace, with plots
  experiment.py      full pipeline: tune detector -> collect rows -> train -> evaluate gates -> CIs
tests/               pytest suite (25 tests); ARC and LRU verified bit-exact vs libCacheSim
```

### Setup
```
pip install numpy pandas matplotlib pytest scikit-learn libcachesim
python -m pytest -q tests          # expect 25 passed, 0 skipped
```
Run everything from the repo root (scripts import `shiftcache.*` and `scripts.*`).

### Data
MSR-Cambridge: SNIA IOTTA repository ("MSR Cambridge Traces"). Put files in `data/`
(e.g. `data/web_0.csv.gz`). Columns: Timestamp, Hostname, DiskNumber, Type, Offset, Size, ResponseTime.
CloudPhysics: via the cacheMon collection (libCacheSim format), not yet integrated.

### Run
Baselines and headroom:
```
python scripts/run_baselines.py --synthetic
python scripts/run_baselines.py --msr data/web_0.csv.gz --fractions 0.01 0.05 0.1
python scripts/headroom.py --synthetic --win 50000
python scripts/headroom.py --splice data/web_0.csv.gz data/src1_2.csv.gz --fraction 0.05
```
Detector (RQ1), ~1 min; writes `results/detector_<trace>_ref<R>.png`:
```
python scripts/detect_eval.py                    # reference = mean of previous 10 windows
python scripts/detect_eval.py --ref-windows 1    # proposal's literal consecutive-window rule
```
Full pipeline (RQ1-RQ5, held-out synthetic servers):
```
python -u scripts/experiment.py --quick --out results/quick | tee results/quick.log   # 3 train / 3 test
python -u scripts/experiment.py --out results/full | tee results/full.log             # 8 train / 8 test
```
Options: `--fraction` (cache size), `--k` (candidates per list), `--win` (ground-truth transition
window), `--w-max` (blend cap), `--models lr gbt`, `--skip-always gbt` (skip the slow always-on run),
`--collect-every` (subsample training decisions). Outputs: `experiment_raw.csv`,
`experiment_summary.csv`, `detection_vs_arc.csv`; `experiment_raw.partial.csv` is written after
each test server. Needs ~2-3 GB RAM.

### Pipeline
1. **Detector** (`detector.py`). Each 1,000-access window becomes a histogram of log2 reuse gaps
   plus a first-access bin. Overlap `sum(min(p, q))` against the mean of the previous `ref_windows`
   windows. Start: overlap < `start_thresh` for `persist` windows. End: after `min_hold` windows,
   overlap >= `end_thresh` for `persist` windows, or `max_hold` windows. The flag only changes at
   window boundaries. Tuned on TRAIN servers only.
2. **Candidates**: the k blocks nearest the LRU end of BOTH T1 and T2, in ARC's own order
   (chosen list's tail first).
3. **Features** (15, `FEATURES`): age, history frequency, last reuse gap, list, position, ARC rank,
   ghost-hit count, p/c, |T1|/c, recent B1/B2 ghost-hit and miss rates, time since gate on.
4. **Label**: candidate reused within `horizon` accesses (default = cache size), from `next_use()`.
   Offline only; never used at decision time.
5. **Decision**: `score = (1 - w) * arc_keep + w * p`, `w = w_max * |2p - 1|`; evict the lowest
   score. The victim goes to the ghost list it came from, so ARC's p adaptation stays consistent.
6. **Gates compared** (RQ4): always-on (HALP-style), random windows with the same lengths as the
   detector's, ground-truth windows, detector.

### Design decisions (record in the report)
- Requests split into 4KB blocks; block hit rate == byte hit rate.
- Write-allocate by default (`simulate(..., write_allocate=False)` for read-cache mode).
- Cache size = fraction of the trace's unique-block footprint.
- Latency: fixed per-block cost (default 100us hit / 5000us miss) -- tune + cite.
- Transition windows for evaluation come from ground truth (synthetic / spliced), never the detector.
- Belady admits every miss (no bypass), matching the policies it bounds.
- Detector compares against a reference of several past windows, not just the previous one:
  with `ref_windows=1` an abrupt shift gives a single-window dip that `persist` filters out, so
  the proposal's literal rule detects nothing (see `detector_*_ref1.png`).
- ARC's p swings and decays after a shift rather than settling. ARC's reaction time is measured
  as accesses until p covers half of its peak excursion; shifts where p moves < 5% of c count as
  "ARC did not react" (e.g. scans, where p does not move).
- Train/test split is by whole server (trace), never by pooled segments.
- Training rows come from detector-flagged windows with ARC making the decisions.
- Model inference uses numpy paths so overhead numbers reflect the model, not sklearn call cost.

### Status of the synthetic pipeline (as of Sep 29, 2026)
Done: simulator + baselines, oracle headroom, detector with tuning, re-ranker pipeline, gating
ablations, bootstrap CIs; all on SYNTHETIC traces.

Preliminary synthetic result (`--quick`, 3 held-out servers; too few for a reliable CI):
detector recall 0.93 / precision 1.00, median delay ~1.8K accesses vs ARC p half-swing ~16K;
GBT gated by the detector +1.72 pts transition hit rate vs ARC, steady state not hurt; always-on
and random gating do not reproduce the gain; LR (AUC 0.60) has no effect.

Open issues:
- GBT[det] roughly equals Oracle-X[det]: run leakage / feature-importance checks before claiming.
- Confidence weight `|2p - 1|` treats p near 0 as confident; with a ~6% positive rate the model
  mostly overrides ARC. Needs a base-rate-relative confidence variant.
- Detector re-trigger for shifts arriving while the flag is already on (not implemented).
- Scan-to-scan shifts are invisible to the reuse-gap signal (all accesses are first-time).

Next: MSR-Cambridge traces (baselines, spliced-pair headroom, real-data mode in `experiment.py`),
full 8/8 synthetic run, CloudPhysics, libCacheSim baselines (LeCaR, CACHEUS, S3-FIFO, SIEVE),
cache-size and k sweeps.

## Limitations
* Real results use the first 0.5M-3M requests of each trace and mostly a 5% cache; unit-size objects except
  in the byte-hit-rate section.
* Spliced shifts are artificial (a full swap between two real volumes); controlled shifts are injected.
* Test sets are small (4 held-out MSR volumes for the controller; 33 traces over two folds for selection).
* The simulation-based selector's cost is measured but not optimised (sampled simulation would cut it).
* The learned selector has 60-105 training rows; more traces are the obvious next step.

## References
* N. Megiddo, D. Modha. ARC: A Self-Tuning, Low Overhead Replacement Cache. FAST 2003.
* Z. Song et al. HALP: Heuristic Aided Learned Preference Eviction Policy for YouTube Content Delivery Network. NSDI 2023.
* D. Yang, D. Berger, K. Li, W. Lloyd. A Learned Cache Eviction Framework with Minimal Overhead (MAT). arXiv 2023.
* Xia et al. Learning-Augmented Heuristics: Simple, yet Smart, Robust and Interpretable Cache Eviction. OSDI 2026.
* N. Beckmann, H. Chen, A. Cidon. LHD: Improving Cache Hit Rate by Maximizing Hit Density. NSDI 2018.
* L. Rodriguez et al. Learning Cache Replacement with CACHEUS. FAST 2021.
* G. Vietri et al. Driving Cache Replacement with ML-based LeCaR. HotStorage 2018.
* J. Yang et al. FIFO Queues are All You Need for Cache Eviction (S3-FIFO). SOSP 2023.
* Y. Zhang et al. SIEVE is Simpler than LRU. NSDI 2024.
* G. Einziger, R. Friedman, B. Manes. TinyLFU: A Highly Efficient Cache Admission Policy. ACM TOS 2017.
* C. Waldspurger et al. Cache Modeling and Optimization using Miniature Simulations. USENIX ATC 2017.
* J. Chen, N. Sharma, T. Khan, S. Liu, B. Chang, A. Akella, S. Shakkottai, R. K. Sitaraman. Darwin: Flexible
  Learning-based CDN Caching. ACM SIGCOMM 2023.
* libCacheSim (https://github.com/1a1a11a/libCacheSim) and the cacheMon cache_dataset collection
  (https://github.com/cacheMon/cache_dataset).
* Traces: D. Narayanan, A. Donnelly, A. Rowstron. Write Off-Loading (MSR-Cambridge). FAST 2008;
  C. Waldspurger et al. Efficient MRC Construction with SHARDS (CloudPhysics). FAST 2015;
  J. Li et al. An In-Depth Analysis of Cloud Block Storage Workloads in Large-Scale Production (Alibaba).
  IISWC 2020; Meta storage traces distributed with CacheLib.
