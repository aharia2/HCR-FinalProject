"""RPO-BagCarry (step 4): RPO-BagMimic (step 3) + a bag with a handle + bag-mass randomization + task rewards.

Observations = step 3 (proprioception + motion command) + ONE extra term (v3): the fixed task target (pickup handle
until the lift, set-down spot after) in the robot torso frame. The bag and the robot start at fixed positions, so on
hardware this needs only odometry + the known placement (no bag sensing). The step 3 checkpoint is padded with zero
input weights for the new term (`pad_checkpoint.py`), so training still starts from the step 3 policy.

v6: the reference is the HOOK-EDITED motion (motion/step2_gmr/hook_edit.py, 910 frames): the hook goes behind and
under the handle, lifts, and at the set-down lowers the bag onto the floor, drops below the bar and pulls back out.
Bag phases follow the reference time step (50 Hz, frames from bag_placement.json v2):
  t <  lift       bag stands at the pickup spot        t in [lift, place_min)  bag hangs from the robot's hook
  t >= place_min  bag stands at the set-down spot (the hook unhooks from it until `release`)
Each episode reset (BeyondMimic starts episodes at sampled points of the clip) puts the bag in the matching state.

v9 (2026-11-19, branch step4-retry): MISS DETECTION + RETRY. The reference clock no longer runs blindly:
  * At CHECK (the reference has stood up enough that the bag should be ~4 cm off the floor, feet still planted)
    the bag must be up, upright and on the hook. If it is, the clock continues (carry, walk, set-down).
  * If not, the clock plays the pickup BACKWARDS (smooth: reference velocities flip sign) to RETRY_FRAME (squatting,
    hook behind the bag), the aim moves to the next point of a search pattern, and the pickup plays again.
    Up to MAX_RETRIES retries. After the last miss the clock plays back to a standing frame and HOLDS there:
    the robot stands still instead of walking off. So the robot never steps away before the bag is confirmed.
  * The pickup aim rewards follow the reference hook path shifted to the COMMANDED handle (known placement +
    odometry error + search offset), i.e. "put the hook exactly where you are told the handle is"; the search
    pattern only works if the policy follows the command.
  * Rewards: the two largest are a pickup bonus (less for later attempts) and a fall penalty. A per-step retry cost
    offsets the tracking reward earned while retrying, so missing on purpose never pays. Disturbing the bag while
    it is not on the hook is penalised.
  * The bag is placed with a small error (HCR_PLACE_XY, HCR_PLACE_YAW), like a hand placement on a tape mark.
  * Sim detects "on the hook" from the bag state; on hardware the same decision comes from the right-arm load
    (joint torques), see docs/step4_bag.md.
"""
import json
import math
import os

import gymnasium as gym
import torch
from isaaclab.assets import ArticulationCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_apply_inverse
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
import isaaclab.sim as sim_utils

from bagmimic import RPOBagMimicEnvCfg, RPOBagMimicPPORunnerCfg
from robolab import ROBOLAB_ROOT_DIR
from robolab.tasks.manager_based.beyondmimic import mdp
from robolab.tasks.manager_based.beyondmimic.mdp.commands import MotionCommand, MotionCommandCfg

HERE = os.path.dirname(os.path.abspath(__file__))
import sys as _sys  # noqa: E402
_sys.path.insert(0, os.path.join(HERE, ".."))
import bag_profiles  # noqa: E402
BAG = bag_profiles.get()     # env HCR_BAG: sim12 (default, v1–v8) | wf (user's paper bag, 9 cm handle)
PLACE = json.load(open(os.path.join(HERE, "..", f"bag_placement{BAG['suffix']}.json")))
BAG_URDF = os.path.join(HERE, "..", "assets", f"bag{BAG['suffix']}.urdf")
HOOK_MOTION = os.path.join(ROBOLAB_ROOT_DIR, "data", "motions", "rpo_bm", f"bag_pickup_IMG_0531_hook{BAG['suffix']}.npz")
F = PLACE["frames"]
SLOW = float(PLACE.get("slow", 1.0))        # v11: reference slowed by this factor (bag_profiles "wfts")


def fr(n):
    """A frame count written for the 1x reference, scaled to the (possibly slowed) reference."""
    return int(round(n * SLOW))


BAR_Z = PLACE["geometry"]["bar_z"]
THROAT_IN_FOREARM = PLACE["hook"]["throat_in_forearm"]
MASS_RANGE = (0.5, 2.0)
ODO_DRIFT = float(os.environ.get("HCR_ODO_DRIFT", 0.03))   # per-episode odometry error on the target observation, ±3 cm in x and y
# v8: pickup practice. Missing the handle never terminates an episode, so robolab's failure-weighted start-time
# sampling never favours the pickup. This fraction of resets starts shortly before the engage manoeuvre instead.
PICK_FOCUS = 0.15        # v8 used 0.35: more pickups but weaker carry/set-down (see docs)
# v10b: share of resets that start at frame 0, the real start. v10 (robolab's failure-weighted sampling) almost
# never started there: from frame 0 the robot drifted while the reference stands still, then walked the wrong way
# (0.8 m off the path at 2.4 s -> anchor termination in 87% of full-task evals).
ZERO_FOCUS = float(os.environ.get("HCR_ZERO_FOCUS", 0.2))
# v11b: share of resets that start just after the lift with the bag already on the hook (carry practice). At v11
# iteration 4800 the bag slid off within 1–2 s of every pickup (0/64 still hooked mid-carry).
HANG_FOCUS = float(os.environ.get("HCR_HANG_FOCUS", 0.15))
PICK_FOCUS_RANGE = (F["lift"] - fr(120), F["lift"] - fr(50))       # frames 152–222: walk-in end → just before "behind"
# v9: retry. Frames of the hook-edited pickup (hook_edit.py PICK: start, behind, under, lift, rejoin).
PICK = PLACE["hook_edit"]["PICK"]
MAX_RETRIES = int(os.environ.get("HCR_MAX_RETRIES", 5))
RETRY_FRAME = PICK["behind"] - fr(6)            # squatting, hook behind the bag, before it slides under the bar
GIVEUP_FRAME = PICK["start"] - fr(24)           # standing, feet planted (feet are planted from ~175 to ~400)
CHECK_RISE = 0.04                            # CHECK = first frame after the lift where the reference hook is 4 cm up
HOOKED_MIN_H = 0.02                          # at CHECK the bag must be >= 2 cm up, upright, handle at the hook
RETRY_CURRICULUM = 0.5                       # pickup-focus resets that start at a random later attempt
# search pattern (along the bar, across the bar) [m] for attempt 0..5: the 9 cm handle catches about ±1.9 cm along
# the bar, so 2 cm steps along the bar cover ±5 cm; the last try goes 2 cm deeper.
SEARCH = [(0.0, 0.0), (0.02, 0.0), (-0.02, 0.0), (0.04, 0.0), (-0.04, 0.0), (0.0, 0.02)]
PLACE_XY = float(os.environ.get("HCR_PLACE_XY", 0.02))                 # bag placement error ± [m]
PLACE_YAW = math.radians(float(os.environ.get("HCR_PLACE_YAW", 5.0)))  # ± [rad]
BONUS_STEPS = 25                             # the pickup bonus is paid over 0.5 s after the confirmation


# v8: v7b stopped at iteration 23476 on "rewards contain NaN". The reward manager runs after terminations but
# before resets, so an env that blows up yields one NaN reward before sim_unstable resets it. Zero those values.
from isaaclab.managers import RewardManager as _RewardManager  # noqa: E402
if not getattr(_RewardManager.compute, "_hcr_nan_safe", False):
    _orig_compute = _RewardManager.compute

    def _nan_safe_compute(self, *a, **k):
        # v11c: also clamp. v11b crashed at iteration 13011: one finite but huge reward (mean -1.3e31) made the
        # action std negative. Largest legitimate step: fall (-50) + drop penalty (-50).
        r = torch.nan_to_num(_orig_compute(self, *a, **k), nan=0.0, posinf=0.0, neginf=0.0)
        return r.clamp(-100.0, 100.0)
    _nan_safe_compute._hcr_nan_safe = True
    _RewardManager.compute = _nan_safe_compute


def yaw_quat_xyzw(yaw: torch.Tensor) -> torch.Tensor:          # Isaac Lab 3.0 quaternions are (x, y, z, w)
    z = torch.zeros_like(yaw)
    return torch.stack([z, z, torch.sin(yaw / 2), torch.cos(yaw / 2)], dim=-1)


class BagMotionCommand(MotionCommand):
    """MotionCommand that also places the bag to match the sampled start time, and exposes bag/hook quantities."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.bag = env.scene["bag"]
        self.forearm_ref = self.cfg.body_names.index("right_elbow_yaw_link")
        self.forearm_robot = self.robot.body_names.index("right_elbow_yaw_link")
        dev = self.device
        self.throat_local = torch.tensor(THROAT_IN_FOREARM, device=dev)
        self.start_pos = torch.tensor(PLACE["start"]["pos"], device=dev)
        self.start_yaw = torch.tensor(PLACE["start"]["yaw"], device=dev)
        self.drop_pos = torch.tensor(PLACE["drop"]["pos"], device=dev)
        self.drop_yaw = torch.tensor(PLACE["drop"]["yaw"], device=dev)
        self.bar_local = torch.tensor([0.0, 0.0, BAR_Z], device=dev)
        self.was_lifted = torch.zeros(self.num_envs, dtype=torch.bool, device=dev)   # bag carried this episode
        # Fixed task targets (bag start and set-down spot are fixed relative to the robot's start, as on the real
        # setup). The policy sees the current target's handle position in its torso frame; on hardware this comes
        # from leg/IMU odometry + the known placement. odo_offset emulates a per-episode odometry error.
        self.odo_offset = torch.zeros(self.num_envs, 3, device=dev)
        # v9 retry state
        n = self.num_envs
        self.dir = torch.ones(n, dtype=torch.long, device=dev)         # +1 forward, -1 rewinding, 0 holding
        self.attempt = torch.zeros(n, dtype=torch.long, device=dev)    # 0 = first try
        self.search_k = torch.zeros(n, dtype=torch.long, device=dev)   # search point the aim currently uses
        self.confirmed = torch.zeros(n, dtype=torch.bool, device=dev)  # bag confirmed on the hook
        self.gave_up = torch.zeros(n, dtype=torch.bool, device=dev)
        self.clip_done = torch.zeros(n, dtype=torch.bool, device=dev)
        self.hold_steps = torch.zeros(n, dtype=torch.long, device=dev)
        self.bonus_left = torch.zeros(n, dtype=torch.long, device=dev)
        self.bonus_scale = torch.zeros(n, device=dev)
        self.bag_spawn_xy = torch.zeros(n, 2, device=dev)
        self.search_tab = torch.tensor(SEARCH, device=dev)
        self._cy_sy = (math.cos(PLACE["start"]["yaw"]), math.sin(PLACE["start"]["yaw"]))
        # CHECK from the reference itself: first frame after the lift where the hook is CHECK_RISE above its lift height
        m = self.motion
        th = m.body_pos_w[:, self.forearm_ref] + quat_apply(m.body_quat_w[:, self.forearm_ref],
                                                            self.throat_local.expand(m.body_pos_w.shape[0], 3))
        z = th[:, 2]
        after = torch.nonzero(z[F["lift"]:] >= z[F["lift"]] + CHECK_RISE).flatten()
        self.check_frame = int(F["lift"] + after[0]) if len(after) else F["lift"] + fr(60)
        # v9b: where the bag bottom would be if it hung seated on the reference hook (throat 2 cm below the bar centre)
        self.ref_bottom = z - PLACE["hook_edit"]["SEAT"] - BAR_Z      # bag bottom in the reference (v10: seat from the profile)
        up = torch.nonzero((torch.arange(len(z), device=dev) >= self.check_frame) & (self.ref_bottom >= 0.06)).flatten()
        self.hang_from = int(up[0]) if len(up) else self.check_frame + fr(15)
        assert RETRY_FRAME < F["lift"] < self.check_frame < PICK["rejoin"] + fr(60), (RETRY_FRAME, self.check_frame)
        print(f"[bagcarry v9] retry: RETRY_FRAME={RETRY_FRAME} CHECK={self.check_frame} GIVEUP_FRAME={GIVEUP_FRAME} "
              f"HANG_FROM={self.hang_from} max retries={MAX_RETRIES}")

    # --- reference velocities follow the clock direction (rewinding plays the clip backwards, holding = still) ---
    @property
    def joint_vel(self):
        return super().joint_vel * self.dir[:, None].float()

    @property
    def body_lin_vel_w(self):
        return super().body_lin_vel_w * self.dir[:, None, None].float()

    @property
    def body_ang_vel_w(self):
        return super().body_ang_vel_w * self.dir[:, None, None].float()

    @property
    def anchor_lin_vel_w(self):
        return super().anchor_lin_vel_w * self.dir[:, None].float()

    @property
    def anchor_ang_vel_w(self):
        return super().anchor_ang_vel_w * self.dir[:, None].float()

    @property
    def search_offset_w(self):
        """Search offset of the current attempt in the world frame (bag x = along the bar, at the nominal yaw)."""
        o = self.search_tab[self.search_k.clamp(max=len(SEARCH) - 1)]
        cy, sy = self._cy_sy
        off = torch.zeros(self.num_envs, 3, device=self.device)
        off[:, 0] = o[:, 0] * cy - o[:, 1] * sy
        off[:, 1] = o[:, 0] * sy + o[:, 1] * cy
        return off * (~self.confirmed).float()[:, None]

    @property
    def cmd_offset_w(self):
        """Commanded handle minus nominal handle: odometry error + search offset (what the robot is told)."""
        return self.odo_offset + self.search_offset_w

    def bag_on_hook(self):
        return ((self.bag_height >= HOOKED_MIN_H) & (self.bag_up_z > 0.8)
                & ((self.robot_throat_w - self.bar_w).norm(dim=-1) < 0.05))

    def _update_command(self):
        t = self.time_steps
        at_check = (self.dir == 1) & (t >= self.check_frame) & ~self.confirmed
        if at_check.any():
            ok = self.bag_on_hook()
            hit = at_check & ok
            self.confirmed |= hit
            self.bonus_left[hit] = BONUS_STEPS
            self.bonus_scale[hit] = 1.0 - 0.1 * self.attempt[hit].float()
            miss = at_check & ~ok
            retry = miss & (self.attempt < MAX_RETRIES)
            self.attempt[retry] += 1
            self.dir[miss] = -1
            self.gave_up |= miss & ~retry
        back = self.dir == -1
        self.dir[back & ~self.gave_up & (t <= RETRY_FRAME)] = 1          # rewound: try again from behind the bag
        self.search_k[back & ~self.gave_up & (t <= RETRY_FRAME)] = self.attempt[back & ~self.gave_up & (t <= RETRY_FRAME)]
        self.dir[back & self.gave_up & (t <= GIVEUP_FRAME)] = 0          # gave up: stand and hold
        # v9b: hold the last frame at the clip end (robolab's RPO config would otherwise restart the motion inside the
        # same episode, teleporting the robot); motion_done ends the episode 0.5 s later
        end = (self.dir == 1) & (t >= self.motion.time_step_total - 1)
        self.dir[end] = 0
        self.clip_done |= end
        self.hold_steps += (self.dir == 0).long()
        self.bonus_left.clamp_(min=0)
        self.time_steps += self.dir - 1                                   # super() adds 1
        super()._update_command()
        self.bonus_left -= (self.bonus_left > 0).long()

    # --- quantities used by rewards / terminations / eval ---
    @property
    def robot_throat_w(self):
        p = self.robot.data.body_pos_w.torch[:, self.forearm_robot]
        q = self.robot.data.body_quat_w.torch[:, self.forearm_robot]
        return p + quat_apply(q, self.throat_local.expand(self.num_envs, 3))

    @property
    def ref_throat_w(self):
        p, q = self.body_pos_w[:, self.forearm_ref], self.body_quat_w[:, self.forearm_ref]
        return p + quat_apply(q, self.throat_local.expand(self.num_envs, 3))

    @property
    def bag_pos_w(self):
        return self.bag.data.root_pos_w.torch

    @property
    def bag_quat_w(self):
        return self.bag.data.root_quat_w.torch

    @property
    def bar_w(self):
        return self.bag_pos_w + quat_apply(self.bag_quat_w, self.bar_local.expand(self.num_envs, 3))

    @property
    def bag_up_z(self):
        up = torch.zeros(self.num_envs, 3, device=self.device); up[:, 2] = 1
        return quat_apply(self.bag_quat_w, up)[:, 2]

    @property
    def bag_height(self):            # bag origin = bottom centre; 0 when standing on the floor
        return self.bag_pos_w[:, 2] - self._env.scene.env_origins[:, 2]

    @property
    def target_handle_w(self):
        """Where the handle should be: the pickup handle until the lift, the set-down handle spot afterwards."""
        org = self._env.scene.env_origins
        start = self.start_pos + torch.tensor([0.0, 0.0, BAR_Z], device=self.device)
        drop = self.drop_pos + torch.tensor([0.0, 0.0, BAR_Z], device=self.device)
        pick = ~self.confirmed & (self.time_steps < PICK["rejoin"] + fr(60))   # v9: pickup target until confirmed
        tgt = torch.where(pick[:, None], start, drop)
        return tgt + org

    # --- reset ---
    def _adaptive_sampling(self, env_ids):
        super()._adaptive_sampling(env_ids)          # failure-weighted start times (robolab)
        # v9b: no starts between the lift and HANG_FROM: the reference hook is too low there to hang the bag on it
        ids = torch.as_tensor(env_ids, device=self.device)
        t = self.time_steps[ids]
        bad = ids[(t >= F["lift"]) & (t < self.hang_from)]
        self.time_steps[bad] = torch.randint(RETRY_FRAME, F["lift"], (len(bad),), device=self.device)
        if PICK_FOCUS > 0 and len(env_ids) > 0:
            ids = torch.as_tensor(env_ids, device=self.device)
            sel = ids[torch.rand(len(ids), device=self.device) < PICK_FOCUS]
            a, b = PICK_FOCUS_RANGE
            self.time_steps[sel] = torch.randint(a, b, (len(sel),), device=self.device)
            later = sel[torch.rand(len(sel), device=self.device) < RETRY_CURRICULUM]
            self.attempt[later] = torch.randint(1, MAX_RETRIES + 1, (len(later),), device=self.device)
            self.search_k[later] = self.attempt[later]
        if HANG_FOCUS > 0 and len(env_ids) > 0:
            ids = torch.as_tensor(env_ids, device=self.device)
            hf = ids[torch.rand(len(ids), device=self.device) < HANG_FOCUS]
            self.time_steps[hf] = torch.randint(self.hang_from, self.hang_from + fr(80), (len(hf),), device=self.device)
            self.attempt[hf] = 0; self.search_k[hf] = 0
        if ZERO_FOCUS > 0 and len(env_ids) > 0:
            ids = torch.as_tensor(env_ids, device=self.device)
            z0 = ids[torch.rand(len(ids), device=self.device) < ZERO_FOCUS]
            self.time_steps[z0] = 0
            self.attempt[z0] = 0; self.search_k[z0] = 0

    def _resample_command(self, env_ids):
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        if len(env_ids) == 0:
            return
        for b in (self.dir,):
            b[env_ids] = 1
        for b in (self.attempt, self.search_k, self.hold_steps, self.bonus_left):
            b[env_ids] = 0
        self.confirmed[env_ids] = False; self.gave_up[env_ids] = False; self.clip_done[env_ids] = False
        super()._resample_command(env_ids)
        t = self.time_steps[env_ids]
        org = self._env.scene.env_origins[env_ids]
        n = len(env_ids)
        pos = torch.zeros(n, 3, device=self.device); yaw = torch.zeros(n, device=self.device)
        before = t < F["lift"]
        hang = ~before & (t < F["place_min"]) & (self.ref_bottom[t] >= 0.03)   # v9b: only where the bag is clear
        after = ~before & ~hang                                                 # on the floor at the set-down spot
        pos[before] = self.start_pos + org[before]; yaw[before] = self.start_yaw
        pos[after] = self.drop_pos + org[after]; yaw[after] = self.drop_yaw
        self.was_lifted[env_ids] = hang
        self.confirmed[env_ids] = t >= self.check_frame
        self.attempt[env_ids] = torch.where(t >= F["lift"], torch.zeros_like(t), self.attempt[env_ids])
        self.search_k[env_ids] = self.attempt[env_ids]
        # v9: hand-placement error of the bag on its tape mark
        jit = (torch.rand(n, 3, device=self.device) * 2 - 1)
        pos[before, :2] += jit[before, :2] * PLACE_XY
        yaw[before] += jit[before, 2] * PLACE_YAW
        self.odo_offset[env_ids, :2] = (torch.rand(n, 2, device=self.device) * 2 - 1) * ODO_DRIFT
        if hang.any():
            # Hang the bag on the ROBOT's hook. The robot was just reset to the reference pose PLUS start noise
            # (root ±5 cm / small rotations, joints ±0.1 rad); super() refreshed forward kinematics, so the
            # robot's body poses are current. (v1 used the reference hook here, so most hanging bags spawned
            # a few cm off the real hook and fell at once.)
            ids = env_ids[hang]
            p = self.robot.data.body_pos_w.torch[ids, self.forearm_robot]
            q = self.robot.data.body_quat_w.torch[ids, self.forearm_robot]
            throat = p + quat_apply(q, self.throat_local.expand(len(ids), 3))
            hy = quat_apply(q, torch.tensor([0.0, 1.0, 0.0], device=self.device).expand(len(ids), 3))
            yaw[hang] = torch.atan2(hy[:, 1], hy[:, 0])
            # v10 fix: the throat point is the bottom of the hook's C. v1–v9 put the bar CENTRE there, which only
            # cleared the hook for the 4–6 mm bars; the 8 mm wft bar started 2 mm inside the hook and was knocked off
            # at once (≈ 50% "bag dropped" in the first v10 run). Now the bar rests on the bottom of the C.
            pos[hang] = throat - torch.tensor([0.0, 0.0, BAR_Z - PLACE["geometry"]["bar_r"]], device=self.device)
        pos[:, 2] += 0.002                                     # spawn just above the floor
        self.bag_spawn_xy[env_ids] = pos[:, :2]
        self.bag.write_root_pose_to_sim_index(root_pose=torch.cat([pos, yaw_quat_xyzw(yaw)], -1), env_ids=env_ids)
        self.bag.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=self.device), env_ids=env_ids)


@configclass
class BagMotionCommandCfg(MotionCommandCfg):
    class_type: type = BagMotionCommand


# --- observation: fixed task target in the robot torso frame (+ odometry error) ---
def target_handle_b(env):
    c = _cmd(env)
    rel = c.target_handle_w + c.cmd_offset_w - c.robot_anchor_pos_w
    return quat_apply_inverse(c.robot_anchor_quat_w, rel)


# --- rewards / terminations (all read the command term) ---
def _cmd(env) -> BagMotionCommand:
    return env.command_manager.get_term("motion")


def _window(cmd, a, b):
    return ((cmd.time_steps >= a) & (cmd.time_steps < b)).float()


def hook_to_handle(env, std: float, start: int = F["lift"] - 60, end: int = F["release"], dz: float = 0.0):
    """Hook throat to the handle bar shifted by dz. v5: before the lift the target is UNDER the bar (dz < 0), inside
    the handle loop: an upward-opening hook must get under the bar and then lift; targeting the bar itself (v1–v4)
    pulled the hook down onto the top of the handle and tipped the bag."""
    c = _cmd(env)
    tgt = c.bar_w + torch.tensor([0.0, 0.0, dz], device=env.device)
    d2 = ((c.robot_throat_w - tgt) ** 2).sum(-1)
    return torch.exp(-d2 / std ** 2) * _window(c, start, end)


def hook_to_ref(env, std: float, windows: tuple):
    """v6: hook throat to the REFERENCE hook throat (absolute, motion frame). The bag is placed where the hook-edited
    reference engages/disengages it, so following the reference hook path there is what threads / releases the
    handle, even when the body is off the reference."""
    c = _cmd(env)
    d2 = ((c.robot_throat_w - c.ref_throat_w) ** 2).sum(-1)
    w = sum(_window(c, a, b) for a, b in windows)
    return torch.exp(-d2 / std ** 2) * w


def bag_lifted(env, height: float):
    """Only an UPRIGHT bag counts (v4): a bag knocked onto its side has its origin ≈ 6 cm up, which v1–v3 rewarded."""
    c = _cmd(env)
    up = (c.bag_up_z > 0.8).float()
    return (c.bag_height / height).clamp(0, 1) * up * _window(c, F["lift"] + fr(20), F["place_min"] - fr(20))


def bag_placed(env, std: float):
    c = _cmd(env)
    xy = c.bag_pos_w[:, :2] - env.scene.env_origins[:, :2] - c.drop_pos[:2]
    ok = (c.bag_up_z > 0.9) & (c.bag_height < 0.03)
    return torch.exp(-(xy ** 2).sum(-1) / std ** 2) * ok.float() * _window(c, F["release"] + fr(25), 10 ** 9)


def bag_knocked_over(env):
    """Bag tipped over (v4: penalised during the whole clip, not only before the lift)."""
    c = _cmd(env)
    return (c.bag_up_z < 0.7).float()


def bag_dropped(env):
    """Bag back on the floor mid-carry AFTER having been carried this episode. Episodes that never hooked the
    bag keep running (tracking rewards, no lift reward) instead of all ending at lift + 1 s."""
    c = _cmd(env)
    c.was_lifted |= (c.bag_height > 0.05) & (c.bag_up_z > 0.8) & c.confirmed     # v9: retries are not drops
    # v9b: "dropped" = on the floor while the reference still holds it >= 10 cm up. v1–v9 used a fixed window up to
    # place_min - 25, but the taller wf bag reaches the floor ~25 frames earlier, so correct set-downs ended as drops.
    # only up to the set-down: after the release the empty hook rises and ref_bottom means nothing
    return (c.was_lifted & c.confirmed & (c.bag_height < 0.03) & (c.ref_bottom[c.time_steps] >= 0.10)
            & (c.time_steps < F["place_min"]))


def bag_relifted(env):
    """v10: after the release the bag must stay on the floor. v9b failure: the hook did not come free at the
    set-down, the rising arm lifted the bag again and threw it ~1 m."""
    c = _cmd(env)
    return (c.bag_height > 0.03).float() * _window(c, F["release"] + fr(10), 10 ** 9)


def hook_to_cmd(env, std: float, windows: tuple):
    """v9: hook throat to the reference hook path SHIFTED to the commanded handle (known placement + odometry error +
    search offset). Before confirmation only."""
    c = _cmd(env)
    tgt = c.ref_throat_w + c.cmd_offset_w
    d2 = ((c.robot_throat_w - tgt) ** 2).sum(-1)
    w = sum(_window(c, a, b) for a, b in windows)
    return torch.exp(-d2 / std ** 2) * w * (~c.confirmed).float()


def pickup_bonus(env):
    """v9: paid over BONUS_STEPS steps once the bag is confirmed on the hook; 1.0 on the first try, -0.1 per retry."""
    c = _cmd(env)
    return (c.bonus_left > 0).float() * c.bonus_scale


def retry_cost(env):
    """v9: 1 per step while retrying or after giving up; offsets the tracking reward earned meanwhile."""
    c = _cmd(env)
    return ((c.attempt > 0) & ~c.confirmed | c.gave_up).float()


def bag_disturbed(env):
    """v9: bag sliding on the floor while not on the hook (kicked / pushed / dragged)."""
    c = _cmd(env)
    v = c.bag.data.root_lin_vel_w.torch[:, :2].norm(dim=-1)
    moved = (c.bag_pos_w[:, :2] - c.bag_spawn_xy).norm(dim=-1)
    on_floor = (c.bag_height < HOOKED_MIN_H) & ~c.confirmed
    return on_floor.float() * ((v / 0.2).clamp(0, 1) + ((moved - 0.01) / 0.04).clamp(0, 1))


def fell(env):
    tm = env.termination_manager
    out = torch.zeros(env.num_envs, device=env.device)
    for k in ("anchor_pos", "anchor_ori", "anchor_pos_3d", "real_fall"):
        if k in tm.active_terms:
            out += tm.get_term(k).float()
    return (out > 0).float()


def bag_drop_penalty(env):
    """v11b: 1 on the step the episode ends because the carried bag was dropped. v11 had no drop penalty while the
    calm-bag terms penalise a bag ON the hook, so dropping it was the cheapest way to stop those penalties."""
    tm = env.termination_manager
    if "bag_dropped" not in tm.active_terms:
        return torch.zeros(env.num_envs, device=env.device)
    return tm.get_term("bag_dropped").float()


def motion_done(env):
    """v9 episodes can last much longer than the clip (retries), so end them shortly after the clip ends."""
    c = _cmd(env)
    return c.clip_done & (c.hold_steps >= 25)


def gave_up_done(env):
    """v9: after the last miss the robot holds a standing pose; end the episode after 3 s of standing."""
    c = _cmd(env)
    return c.gave_up & (c.hold_steps >= 150)


def sim_unstable(env):
    """Reset envs whose physics blew up (non-finite or extreme robot/bag state) BEFORE observations are computed.
    v7 crashed at iteration ~21710 with NaN in the policy observations (one env out of 4096)."""
    c = _cmd(env)
    r = c.robot.data
    vals = [r.joint_pos.torch, r.joint_vel.torch, r.root_pos_w.torch, c.bag_pos_w, c.bag.data.root_lin_vel_w.torch]
    bad = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for v in vals:
        bad |= ~torch.isfinite(v).all(-1)
    bad |= r.joint_vel.torch.abs().amax(-1) > 100.0
    bad |= c.bag.data.root_lin_vel_w.torch.norm(dim=-1) > 20.0
    bad |= (c.bag_pos_w - env.scene.env_origins).abs().amax(-1) > 50.0
    return bad


# ---------------- v11 (2026-12-02): SAFETY FIRST, then a calm bag ----------------
# User: "make sure the robot doesn't fall, make sure it obeys all joint limits ... close to 100% of the time. Then
# we add all the bag related goals ... place it down gently ... there should be a reward to minimize the bag motion."
FALL_BASE_Z = 0.28                  # base_link height [m]; the reference squats down to 0.41 m
FALL_TILT = math.radians(45.0)      # base tilt from vertical; the reference stays within 12 deg
SOFT_VEL = 0.9                      # joint speed penalised above 90% of the actuator limit (arms 8, legs 25 rad/s)


def _t(x):
    return x.torch if hasattr(x, "torch") else x


def real_fall(env):
    """A real fall (torso low or tipped), unlike the anchor terminations, which fire on deviation from the reference."""
    r = env.scene["robot"].data
    z = _t(r.root_pos_w)[:, 2] - env.scene.env_origins[:, 2]
    g = _t(r.projected_gravity_b)
    return (z < FALL_BASE_Z) | (-g[:, 2] < math.cos(FALL_TILT))


def joint_hard_limit(env):
    """Radians beyond the HARD joint position limits (URDF), summed over joints. Must stay 0 on hardware."""
    r = env.scene["robot"].data
    q = _t(r.joint_pos); lim = _t(r.joint_pos_limits)
    return ((lim[..., 0] - q).clamp(min=0) + (q - lim[..., 1]).clamp(min=0)).clamp(max=0.5).sum(-1)


def joint_soft_limit(env):
    """Radians beyond the SOFT position limits (90% of the range, robot cfg), summed over joints."""
    r = env.scene["robot"].data
    q = _t(r.joint_pos); lim = _t(r.soft_joint_pos_limits)
    return ((lim[..., 0] - q).clamp(min=0) + (q - lim[..., 1]).clamp(min=0)).clamp(max=0.5).sum(-1)


def joint_vel_over(env, ratio: float = SOFT_VEL):
    """rad/s above ratio x the joint velocity limit, summed over joints (clipped per joint at 20 rad/s)."""
    r = env.scene["robot"].data
    qd = _t(r.joint_vel).abs(); lim = _t(r.joint_vel_limits)
    return (qd - ratio * lim).clamp(min=0, max=20).sum(-1)


def _hooked(c):
    return c.confirmed & (c.bag_height > 0.02) & (c.time_steps < F["release"])


def bag_swing(env):
    """Bag swinging on the hook: squared tilt rate (roll/pitch angular velocity) while carried, clipped at 25."""
    c = _cmd(env)
    w = _t(c.bag.data.root_ang_vel_w)
    return (w[:, :2] ** 2).sum(-1).clamp(max=25.0) * _hooked(c).float()


def bag_tilt(env):
    """Bag tilt while carried: 1 - cos(tilt) (30 deg -> 0.13), clipped at 0.5."""
    c = _cmd(env)
    return (1.0 - c.bag_up_z).clamp(0, 0.5) * _hooked(c).float()


def bag_bob(env):
    """Bag translating relative to the hook (sway / bounce): |v_bag - v_forearm|^2 while carried, clipped at 4."""
    c = _cmd(env)
    vb = _t(c.bag.data.root_lin_vel_w)
    vh = _t(c.robot.data.body_lin_vel_w)[:, c.forearm_robot]
    return ((vb - vh) ** 2).sum(-1).clamp(max=4.0) * _hooked(c).float()


def bag_hard_landing(env):
    """Set the bag down GENTLY: downward speed above 0.15 m/s while the carried bag is within 4 cm of the floor."""
    c = _cmd(env)
    vz = _t(c.bag.data.root_lin_vel_w)[:, 2]
    near = c.was_lifted & (c.bag_height < 0.04)
    return (-vz - 0.15).clamp(0, 3) * near.float() * _window(c, F["lift"], F["release"] + fr(40))


def bag_moving_after_release(env):
    """After the release the bag must stay still (v10b 'successes' flung it at 2.3 m/s and it landed upright)."""
    c = _cmd(env)
    v = _t(c.bag.data.root_lin_vel_w).norm(dim=-1)
    w = _t(c.bag.data.root_ang_vel_w).norm(dim=-1)
    return ((v - 0.05).clamp(0, 3) + 0.2 * (w - 0.2).clamp(0, 10)) * _window(c, F["release"], 10 ** 9)


@configclass
class RPOBagCarryEnvCfg(RPOBagMimicEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        # Isaac Lab 3.0's URDF importer always builds an articulation, so the bag is a 0-joint articulation
        # (RigidObjectCfg with a URDF spawn fails: "No articulations matching .../Bag/Geometry/bag").
        self.scene.bag = ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/Bag",
            spawn=sim_utils.UrdfFileCfg(asset_path=BAG_URDF, fix_base=False, activate_contact_sensors=False,
                                        joint_drive=None),
            init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.5), joint_pos={}, joint_vel={}),
            actuators={},
        )
        old = self.commands.motion
        self.commands.motion = BagMotionCommandCfg(**{k: getattr(old, k) for k in old.__dataclass_fields__
                                                     if k != "class_type"})
        self.events.bag_mass = EventTerm(
            func=mdp.randomize_rigid_body_mass, mode="startup",
            params={"asset_cfg": SceneEntityCfg("bag"), "mass_distribution_params": MASS_RANGE, "operation": "abs"})
        # v6: hook-edited reference motion (motion/step2_gmr/hook_edit.py): the hook goes behind/under the handle,
        # lifts, and at the set-down lowers, drops below the bar and pulls back out.
        self.commands.motion.motion_file = HOOK_MOTION
        # seated on the bar while carrying
        self.rewards.hook_to_handle = RewTerm(func=hook_to_handle, weight=1.0, params={
            "std": 0.05, "start": F["lift"], "end": F["place_min"]})
        # follow the reference hook path through the RELEASE manoeuvre (set-down spot, absolute)
        rel_windows = ((F["place_min"] - fr(10), F["release"] + fr(20)),)
        self.rewards.hook_to_ref = RewTerm(func=hook_to_ref, weight=2.0, params={"std": 0.04, "windows": rel_windows})
        self.rewards.hook_to_ref_coarse = RewTerm(func=hook_to_ref, weight=1.0, params={"std": 0.20, "windows": rel_windows})
        # v9: the PICKUP aim follows the reference hook path shifted to the commanded handle (v6–v8: absolute path)
        eng = ((F["lift"] - fr(70), PICK["rejoin"] + fr(40)),)          # covers CHECK (~336 for wf); only before confirmation
        self.rewards.hook_to_cmd = RewTerm(func=hook_to_cmd, weight=6.0, params={"std": 0.04, "windows": eng})
        self.rewards.hook_to_cmd_coarse = RewTerm(func=hook_to_cmd, weight=3.0, params={"std": 0.12, "windows": eng})
        self.rewards.hook_to_cmd_fine = RewTerm(func=hook_to_cmd, weight=4.0, params={
            "std": 0.02, "windows": ((F["lift"] - fr(30), F["lift"] + fr(5)),)})
        # v9: the two largest rewards (user, 2026-11-19): pick the bag up, do not fall
        self.rewards.pickup_bonus = RewTerm(func=pickup_bonus, weight=60.0)      # 60 x 25 steps x 0.02 s = 30 per pickup
        self.rewards.fall = RewTerm(func=fell, weight=-2500.0)                   # one step: -50 (v11: > pickup bonus 30)
        self.rewards.retry_cost = RewTerm(func=retry_cost, weight=-4.0)
        self.rewards.bag_disturbed = RewTerm(func=bag_disturbed, weight=-2.0)
        self.rewards.bag_lifted = RewTerm(func=bag_lifted, weight=4.0, params={"height": 0.15})
        self.rewards.bag_placed = RewTerm(func=bag_placed, weight=4.0, params={"std": 0.2})          # v10: 1 -> 4
        self.rewards.bag_relifted = RewTerm(func=bag_relifted, weight=-20.0)                           # v10: -0.4/step
        self.rewards.bag_knocked_over = RewTerm(func=bag_knocked_over, weight=-1.0)
        # v11 safety (top priority): real falls end the episode; joint limits are heavily penalised.
        # Per-step scale (Isaac multiplies by dt = 0.02): the summed tracking rewards earn ~ +0.15 per step.
        self.terminations.real_fall = DoneTerm(func=real_fall)
        self.rewards.joint_pos_limits.weight = -100.0                                  # stock -10 (soft 90% limits)
        self.rewards.joint_hard_limit = RewTerm(func=joint_hard_limit, weight=-2000.0)  # 0.01 rad over -> -0.4/step
        self.rewards.joint_vel_over = RewTerm(func=joint_vel_over, weight=-5.0)        # 5 rad/s over -> -0.5/step
        # v11 calm bag (second priority)
        self.rewards.bag_swing = RewTerm(func=bag_swing, weight=-0.5)                  # 3.5 rad/s -> -0.12/step
        self.rewards.bag_tilt = RewTerm(func=bag_tilt, weight=-20.0)                   # 30 deg -> -0.05/step
        self.rewards.bag_bob = RewTerm(func=bag_bob, weight=-2.0)                      # 1 m/s -> -0.04/step
        self.rewards.bag_hard_landing = RewTerm(func=bag_hard_landing, weight=-20.0)   # 1 m/s -> -0.34/step
        self.rewards.bag_moving_after_release = RewTerm(func=bag_moving_after_release, weight=-10.0)
        self.terminations.bag_dropped = DoneTerm(func=bag_dropped)
        self.rewards.bag_drop_penalty = RewTerm(func=bag_drop_penalty, weight=-2500.0)   # v11b: -50 once, = a fall
        self.terminations.sim_unstable = DoneTerm(func=sim_unstable)
        self.terminations.motion_done = DoneTerm(func=motion_done, time_out=True)
        self.terminations.gave_up_done = DoneTerm(func=gave_up_done, time_out=True)
        # v9: room for 5 retries (each ~4.5 s: rewind + replay) plus giving up
        clip_s = PLACE["frames"]["total"] / PLACE["fps"]
        self.episode_length_s = clip_s + (MAX_RETRIES + 1) * 5.0 * SLOW + 5.0
        # v3: policy + critic see the fixed task target (appended LAST so step-3 weights can be padded with zeros)
        self.observations.policy.target_handle_b = ObsTerm(func=target_handle_b, noise=Unoise(n_min=-0.01, n_max=0.01))
        self.observations.critic.target_handle_b = ObsTerm(func=target_handle_b)


@configclass
class RPOBagCarryPPORunnerCfg(RPOBagMimicPPORunnerCfg):
    experiment_name = "rpo_bagcarry"


if "RPO-BagCarry" not in gym.registry:
    gym.register(
        id="RPO-BagCarry",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={"env_cfg_entry_point": f"{__name__}:RPOBagCarryEnvCfg",
                "rsl_rl_cfg_entry_point": f"{__name__}:RPOBagCarryPPORunnerCfg"},
    )
