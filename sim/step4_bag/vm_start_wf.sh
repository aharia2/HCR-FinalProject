#!/usr/bin/env bash
# Runs on the VM (after the files below are uploaded): fine-tune step 4 for the user's paper bag (HCR_BAG=wf:
# 30 x 17 x 35 cm, 9 x 9 cm handle) from a step 4 checkpoint, then run the test matrix and shut down.
#   Upload first: sim/step4_bag/{bag_profiles.py,bag_placement_wf.json,assets/bag_wf.urdf,bagcarry/__init__.py}
#   -> ~/hcr/sim/step4_bag/..., bag_pickup_IMG_0531_hook_wf.npz -> ~/roboparty_train/robolab/data/motions/rpo_bm/
# Usage: RESUME=<model.pt> ITERS=6000 bash ~/vm_start_wf.sh   (v11: HCR_BAG=wfts RESUME=none = fresh policy)
set -u
export HCR_BAG=${HCR_BAG:-wf}                      # v10: wft (trapezium handle)
export HCR_MAX_RETRIES=${HCR_MAX_RETRIES:-5}       # v10: 2
SUF=$(python3 -c "import sys; sys.path.insert(0, '$HOME/hcr/sim/step4_bag'); import bag_profiles; print(bag_profiles.get()['suffix'])")
: "${RESUME:?set RESUME to the starting checkpoint}"
test -f ~/roboparty_train/robolab/data/motions/rpo_bm/bag_pickup_IMG_0531_hook$SUF.npz || { echo "motion missing"; exit 1; }
[ -d ~/eval_final ] && mv ~/eval_final ~/eval_final_prev_$(date +%s) && mv ~/eval_final.log ~/eval_final_prev.log
RESUME=$RESUME ITERS=${ITERS:-6000} bash ~/swap_step4_run.sh $HCR_BAG
sleep 2; nohup ~/vm_eval_final.sh >/dev/null 2>&1 &
sudo shutdown -h +$(( ${ITERS:-6000} * 3 / 60 + 240 ))   # v9: ~2.3 s/iteration on the V100 + longer evals (retries)
