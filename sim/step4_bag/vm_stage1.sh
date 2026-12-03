#!/usr/bin/env bash
# Runs on the VM (step 4 v12 stage 1): train RPO-SafeMimic (robot only, slow hook-edited motion, safety terms) from
# the step 3 checkpoint, then run the safety test (clean + randomized, 256 envs) on the final checkpoint, shut down.
# Usage: ITERS=5000 nohup bash ~/vm_stage1.sh > ~/stage1.log 2>&1 &
set -u
export HCR_BAG=wfts
cd ~/roboparty_train && source .venv/bin/activate
CK=~/roboparty_train/logs/rsl_rl/rpo_bagmimic_walk/2026-11-17_19-14-00/model_14999.pt
sudo shutdown -h +$(( ${ITERS:-5000} * 2 / 60 + 120 ))          # hard cap
echo "$(date -u) training from $CK"
PYTHONPATH=~/hcr/sim/step3_train:~/hcr/sim/step4_bag python ~/hcr/sim/step4_bag/train_safemimic.py \
  --task=RPO-SafeMimic --viz=none --logger=tensorboard --num_envs=4096 --max_iterations=${ITERS:-5000} \
  --checkpoint="$CK" > ~/train_safe.log 2>&1
D=$(ls -td ~/roboparty_train/logs/rsl_rl/rpo_safemimic/*/ | head -1)
N=$(ls $D | sed -n "s/^model_\([0-9]*\)\.pt$/\1/p" | sort -n | tail -1); FIN=$D/model_$N.pt
echo "$(date -u) training ended, final $FIN"
for M in clean randomized; do
  PYTHONPATH=~/hcr/sim/step3_train:~/hcr/sim/step4_bag timeout 1500 python ~/hcr/sim/step4_bag/eval_safe.py \
    --task=RPO-SafeMimic --num_envs=256 --viz=none --checkpoint="$FIN" --mode=$M --out=$HOME/safe_stage1 \
    --tag=stage1_new_$M > ~/safe_run.log 2>&1
  echo "$M: $(grep RESULT ~/safe_run.log | cut -c1-300)"
done
echo "ALL DONE $(date -u)"
sudo shutdown -c; sudo shutdown -h +15
