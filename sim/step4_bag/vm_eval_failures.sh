#!/bin/bash
# Save failure trajectories for videos (v9b): bag slipping off during the carry, give-up after 5 retries, a fall.
CK=$(ls -t ~/roboparty_train/logs/rsl_rl/rpo_bagcarry/*/model_*.pt | head -1)
cd ~/roboparty_train && source .venv/bin/activate
run() { HCR_SAVE=$1 PYTHONPATH=~/hcr/sim/step3_train:~/hcr/sim/step4_bag timeout 1200 python ~/hcr/sim/step4_bag/eval_bagcarry.py \
  --task=RPO-BagCarry --num_envs=64 --viz=none --checkpoint="$CK" --mass=1 --mode=clean --start=$2 --out=$HOME/eval_fail \
  > ~/eval_fail_$1.log 2>&1; echo "$1: $(grep -o '"saved_kind": "[a-z]*"' ~/eval_fail_$1.log)"; }
run slip lift; run gaveup zero; run fell zero
echo "ALL DONE $(date -u)"
