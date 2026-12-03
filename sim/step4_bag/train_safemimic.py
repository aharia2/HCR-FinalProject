"""Stage 1 training (step 4 v12): RPO-SafeMimic, robot only, resumed from the step 3 checkpoint.

    cd ~/roboparty_train && source .venv/bin/activate
    HCR_BAG=wfts PYTHONPATH=~/hcr/sim/step3_train:~/hcr/sim/step4_bag python ~/hcr/sim/step4_bag/train_safemimic.py \
        --task=RPO-SafeMimic --viz=none --logger=tensorboard --num_envs=4096 --max_iterations=N --checkpoint=<step3 model.pt>
"""
import sys

import robolab.tasks  # noqa: F401
import bagmimic  # noqa: F401
import safemimic  # noqa: F401
from isaaclab_rl.entrypoints.backends.train_rsl_rl import run

if __name__ == "__main__":
    run(sys.argv[1:])
