#!/bin/bash
# Unattended follow-up of the CSI500 pool-100 runs, one short check every 30 minutes (the job
# resubmits itself with --begin), so nothing depends on a connection from outside:
#   1. rysy_tick.sh: pin pending jobs to our nodes with a free GPU, warn near the file quota.
#   2. Copy each finished seed's final pool into the pools_csi500_* folders and pack its
#      intermediate pools into one tarball (file quota).
#   2b. Restart seeds whose job died without a final pool (at most 3 times each).
#   3. Once (marker files in results/autopilot): CSI300 backtest with 20 seeds per policy and
#      other top-k / drop-n settings.
#   4. When all 20 seeds of both policies are in: 20-seed scoring, paired test and CSI500 backtest.
# Heavy steps run in their own CPU-only jobs; the summary goes to results/autopilot/summary.txt.
# Start: sbatch autopilot.sbatch   Stop: touch results/autopilot/STOP
#SBATCH -J ag-auto
#SBATCH -A g107-2971
#SBATCH -p gpu
#SBATCH -c 1
#SBATCH --mem=2G
#SBATCH -t 00:20:00
#SBATCH -o logs/%x_%j.log
set -uo pipefail
cd ~/alphagen
A=results/autopilot; P=results/alphagen_csi300_paper
mkdir -p $A
[ -e $A/STOP ] && { echo "STOP file present, not resubmitting"; exit 0; }
log() { echo "$(date '+%F %T') $*" | tee -a $A/summary.txt; }

bash rysy_tick.sh | while read -r l; do log "tick: $l"; done

# 2. collect final pools
for tag in lstm tf; do
  if [ $tag = tf ]; then dest=$P/pools_csi500_transformer_p100; suffix=_rl_tf; else dest=$P/pools_csi500_p100; suffix=_rl; fi
  for s in $(seq 0 19); do
    [ -e $dest/seed${s}_401408_steps_pool.json ] && continue
    for d in out/results/csi500_100_${s}_*${suffix}; do
      [ "${d%$suffix}$suffix" = "$d" ] || continue
      f=$d/401408_steps_pool.json
      [ -e "$f" ] || continue
      cp "$f" $dest/seed${s}_401408_steps_pool.json && log "collected csi500 $tag seed $s from $d"
      inter=$(ls $d | grep -E '^[0-9]+_steps_pool\.json$' | grep -v '^401408_')
      if [ -n "$inter" ] && [ ! -e $d/pools_intermediate.tar.gz ]; then
        (cd $d && tar czf pools_intermediate.tar.gz $inter && tar tzf pools_intermediate.tar.gz | wc -l | grep -qx "$(echo "$inter" | wc -l)" && rm -f $inter) \
          && log "packed $(echo "$inter" | wc -l) intermediate pools in $d"
      fi
      break
    done
  done
done

# 2b. resume seeds whose job died (time limit, OOM, node failure) without a final pool; at most
#     3 restarts per seed. Training resumes from the latest checkpoint.
queued=$(squeue -u $USER -h -r -o "%j %K")
for tag in lstm tf; do
  if [ $tag = tf ]; then dest=$P/pools_csi500_transformer_p100; name=ag-c5tf100; env="RUN_TAG=tf ALPHAGEN_POLICY=transformer ALPHAGEN_OBS_OFFSET=1"
  else dest=$P/pools_csi500_p100; name=ag-c5lstm100; env=""; fi
  for s in $(seq 0 19); do
    [ -e $dest/seed${s}_401408_steps_pool.json ] && continue
    echo "$queued" | grep -qx "$name $s" && continue
    n=$(grep -c "^$tag $s\$" $A/restarts 2>/dev/null)
    [ "${n:-0}" -ge 3 ] && continue
    id=$(env INDEX=csi500 POOL=100 $env sbatch --parsable -J $name --array=$s train.sbatch) \
      && echo "$tag $s" >> $A/restarts && log "restarted csi500 $tag seed $s (no final pool, no job) as $id"
  done
done

HDR='#!/bin/bash
#SBATCH -A g107-2971
#SBATCH -p gpu
#SBATCH -c 4
#SBATCH --mem=128G
#SBATCH -t 2-00:00:00
#SBATCH -o logs/%x_%j.log
set -uo pipefail
source ~/miniforge3/etc/profile.d/conda.sh
conda activate alphagen
cd ~/alphagen
export PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=
P=results/alphagen_csi300_paper'

# 3. CSI300 backtests (once)
if [ ! -e $A/bt300.submitted ]; then
  cat > $A/bt300.sbatch <<EOF
$HDR
G1="lstm_pool100=\$P/pools_poolsize/pool100_seed*_401408_steps_pool.json"
G2="transformer_pool100=\$P/pools_transformer_p100/seed*_401408_steps_pool.json"
for kn in "50 5" "30 3" "100 10" "50 2" "50 10"; do
  set -- \$kn
  TOP_K=\$1 N_DROP=\$2 python -u scripts/backtest_pools.py csi300 SH000300 results/backtest_20seeds "\$G1" "\$G2"
done
echo "\$(date '+%F %T') CSI300 backtests (20 seeds, 5 settings) finished: results/backtest_20seeds" >> results/autopilot/summary.txt
EOF
  id=$(sbatch --parsable -J ag-bt300 $A/bt300.sbatch) && touch $A/bt300.submitted && log "submitted CSI300 backtests as job $id"
fi

# 4. CSI500 20-seed analysis
n_lstm=$(ls $P/pools_csi500_p100/seed*_401408_steps_pool.json 2>/dev/null | wc -l)
n_tf=$(ls $P/pools_csi500_transformer_p100/seed*_401408_steps_pool.json 2>/dev/null | wc -l)
[ -e $A/last_counts ] && [ "$(cat $A/last_counts)" = "$n_lstm $n_tf" ] || log "CSI500 final pools: LSTM $n_lstm/20, Transformer $n_tf/20"
echo "$n_lstm $n_tf" > $A/last_counts
if [ "$n_lstm" -ge 20 ] && [ "$n_tf" -ge 20 ] && [ ! -e $A/c500.submitted ]; then
  cat > $A/c500.sbatch <<EOF
$HDR
python -u scripts/ensemble.py csi500 \\
  "csi500_lstm_20=\$P/pools_csi500_p100/seed*_401408_steps_pool.json" \\
  "csi500_transformer_20=\$P/pools_csi500_transformer_p100/seed*_401408_steps_pool.json" | tee results/autopilot/ensemble_csi500_20.txt
{ echo "== CSI500 20 seeds: MEAN / ENSEMBLE (test)"; grep -E "^==|test (MEAN|ENSEMBLE)" results/autopilot/ensemble_csi500_20.txt
  python scripts/paired_test.py results/autopilot/ensemble_csi500_20.txt csi500_transformer_20 csi500_lstm_20; } | tee -a results/autopilot/summary.txt
python -u scripts/backtest_pools.py csi500 SH000905 results/backtest_20seeds \\
  "csi500_lstm=\$P/pools_csi500_p100/seed*_401408_steps_pool.json" \\
  "csi500_transformer=\$P/pools_csi500_transformer_p100/seed*_401408_steps_pool.json"
echo "\$(date '+%F %T') CSI500 backtest finished: results/backtest_20seeds" >> results/autopilot/summary.txt
EOF
  id=$(sbatch --parsable -J ag-c500 $A/c500.sbatch) && touch $A/c500.submitted && log "all 40 CSI500 pools in; submitted scoring, paired test and backtest as job $id"
fi

# stop once everything is submitted and our training jobs are gone
if [ -e $A/c500.submitted ] && ! squeue -u $USER -h -o %j | grep -qE "ag-c5|ag-bt300|ag-c500"; then
  log "all done, autopilot stopping"; exit 0
fi
sbatch --begin=now+30minutes autopilot.sbatch > /dev/null || log "WARNING could not resubmit autopilot"
