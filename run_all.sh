#!/usr/bin/env bash
# Complete sequence of the experiments: bash run_all.sh [data] [training] [main] [conditions] [messages] [parts] [results]
# Without arguments, all stages run in this order. WORKERS (at most 10) sets the number of parallel processes.
set -euo pipefail
cd "$(dirname "$0")/monty"
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
PY=${PYTHON:-python}
WORKERS=${WORKERS:-2}
run() { echo "== $*"; "$PY" "$@"; }
par() { # all periods are distributed over the workers
  echo "== $* ($WORKERS workers)"
  local pids=() w
  for ((w = 0; w < WORKERS; w++)); do "$PY" "$@" "$w" "$WORKERS" & pids+=($!); done
  for w in "${pids[@]}"; do wait "$w"; done
}

data() {
  run get_data.py                                  # public raw files, about 6 GB
  run build_pm.py
  run build_wow.py
  for p in design pretrain test; do run build_episodes.py $p; done
  run build_subsets.py
  run build_long.py
}

training() {
  # filters.json contains the constants of the article, and tune.py repeats the random search on which they are based
  run tune.py 45 1
  run gating_inputs.py main main                   # inputs of the gating network for each kind of message
  run gating_inputs.py open open
  run gating_inputs.py turn turn
  run gating_inputs.py score score
  SUMMARY=mean run gating_inputs.py score mean
  run inputs_both.py
  run run_maximum.py inputs
  run run_components.py inputs 0
  run run_components.py inputs 1
  run run_components.py merge
  for s in 0 1 2; do run train_gating.py main main_$s 3000 $s; done
  for m in open turn score mean both mix parts; do run train_gating.py $m ${m}_0 3000 0; done
  MODE=message run train_gating.py main message_0 3000 0
  for m in time keep04 keep0123 keep0; do MODE=$m run train_gating.py main ${m}_0 3000 0; done
  run train_gating.py main exLoad_0 3000 0 Load
  run train_gating.py main exPM2_0 3000 0 PM2.5
  run train_gating.py main exTemperature_0 3000 0 Temperature
  run train_gating.py main exTraffic_0 3000 0 Traffic
}

main() {
  run run_monty.py const 0 1
  par run_monty.py main
  par run_monty.py more
  par run_classical.py                             # messages of the maximum rule
  par run_neural.py test neural_maximum
  PERIODS=0,2,4,6,8,10,63,66,71,72,47,48,55,56 par_neural_long
  par run_compared.py classic                      # messages of the resting rule
  par run_compared.py neural
  run tune_truncated.py max
  run tune_truncated.py rest
  par run_truncated.py
  run run_cover.py
  run run_pretrained.py KITS 12000                 # neural methods with training in the design networks
  run run_pretrained.py iTransformer 12000
  run run_pretrained.py GRIN 8000
  run run_pretrained.py ImputeFormer 8000
  run run_pretrained.py iTransformer 12000 128
  run run_pretrained.py GRIN 8000 48
  par run_measured.py
  run summarize_measured.py
}
par_neural_long() { # longer training in 14 periods
  local pids=() w
  for ((w = 0; w < WORKERS; w++)); do "$PY" run_neural.py test neural_long "$w" "$WORKERS" GRIN,not-MIWAE,ImputeFormer,SAITS 1500 0 & pids+=($!); done
  for w in "${pids[@]}"; do wait "$w"; done
}

conditions() {
  for m in cond fault heard size grow long; do par run_monty.py $m; done
  for m in cond fault; do par run_conditions.py $m; done
  par run_loss.py design                           # treatment of lost messages, compared in the design networks
  par run_loss.py test
  par run_robin_size.py
  par tune_rest_by_size.py
  par run_spikes.py
  run run_spikes_check.py
}

messages() {
  run run_rules.py
  run run_design_messages.py
  run run_silence.py
  run run_mean.py
  run run_choice.py design
  run run_choice.py test
  run run_tod.py
  run run_peaks.py
  run run_all_readings.py
  for m in msg msg2 len len4 bias stress; do par run_messages.py $m; done
  run run_maximum.py eval
  run run_components.py eval
  run run_bits.py
  par run_quantized.py
}

parts() {
  run theory.py
  run run_truncation.py
  par run_conditions.py parts
  run run_variants.py
}

results() {
  cd ../figures
  run evaluate.py
  run export_figure_data.py
  for f in fig[1-9]_*.py; do run "$f"; done
  cd ../tables
  run make_tables.py
  run text_numbers.py
  cd ../monty
}

for stage in "${@:-data training main conditions messages parts results}"; do for s in $stage; do "$s"; done; done
