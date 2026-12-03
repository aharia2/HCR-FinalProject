"""RPO-SafeMimic (step 4 v12 stage 1, 2026-12-03): robot only, no bag. Track the reference motion SAFELY.

User priority (2026-12-02): "make sure the robot doesn't fall, make sure it obeys all joint limits, close to 100% of
the time. Then we add all the bag related goals." v11 (everything at once, from scratch) learned to give up on the
bag, so the two goals are now trained in two stages. Stage 1 = step 3's RPO-BagMimic (motion tracking) plus:
  * the reference: the hook-edited, 1.5x slower clip (HCR_BAG=wfts), or HCR_SAFE_MOTION=old for step 3's clip
  * a real-fall termination (base below 0.28 m or tilted > 45 deg), fall penalty -50
  * heavy penalties for the hard joint position limits, the soft (90%) limits, and joint speeds above 90% of the
    actuator limits (the bagcarry v11 terms)
  * the per-step reward clamp (bagcarry v11c)
Observation layout = RPO-BagMimic (step 3), so it resumes from the step 3 checkpoint unchanged; stage 2 pads it
for RPO-BagCarry's target observation (pad_checkpoint.py), as v3+ did.
"""
import os

import gymnasium as gym
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

import bagcarry
from bagcarry import fell, joint_hard_limit, joint_vel_over, real_fall
from bagmimic import MOTION as STEP3_MOTION
from bagmimic import RPOBagMimicEnvCfg, RPOBagMimicPPORunnerCfg

USE_OLD = os.environ.get("HCR_SAFE_MOTION", "new") == "old"
MOTION = STEP3_MOTION if USE_OLD else bagcarry.HOOK_MOTION
CLIP_S = 17.0 if USE_OLD else bagcarry.PLACE["frames"]["total"] / bagcarry.PLACE["fps"]


@configclass
class RPOSafeMimicEnvCfg(RPOBagMimicEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.motion_file = MOTION
        self.episode_length_s = CLIP_S + 1.0
        self.terminations.real_fall = DoneTerm(func=real_fall)
        self.rewards.fall = RewTerm(func=fell, weight=-2500.0)                          # -50 once (any fall)
        self.rewards.joint_pos_limits.weight = -100.0                                  # stock -10 (soft 90% limits)
        self.rewards.joint_hard_limit = RewTerm(func=joint_hard_limit, weight=-2000.0)  # 0.01 rad over -> -0.4/step
        self.rewards.joint_vel_over = RewTerm(func=joint_vel_over, weight=-5.0)        # 5 rad/s over -> -0.5/step


@configclass
class RPOSafeMimicPPORunnerCfg(RPOBagMimicPPORunnerCfg):
    experiment_name = "rpo_safemimic"


if "RPO-SafeMimic" not in gym.registry:
    gym.register(
        id="RPO-SafeMimic",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={"env_cfg_entry_point": f"{__name__}:RPOSafeMimicEnvCfg",
                "rsl_rl_cfg_entry_point": f"{__name__}:RPOSafeMimicPPORunnerCfg"},
    )
