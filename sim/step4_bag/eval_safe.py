"""Stage-1 safety test (step 4 v12): play the whole reference from frame 0 and check falls and joint limits.

    HCR_BAG=wfts [HCR_SAFE_MOTION=old] PYTHONPATH=~/hcr/sim/step3_train:~/hcr/sim/step4_bag \
      python ~/hcr/sim/step4_bag/eval_safe.py --task=RPO-SafeMimic --num_envs=64 --viz=none \
      --checkpoint=<model.pt> --mode=clean|randomized --out=<dir> [--tag=name]

Per env: real fall (base < 0.28 m or tilted > 45 deg), any other termination (deviation from the reference),
largest excess over the HARD joint position limits, over the soft (90%) limits, joint speed above the actuator
limit, and the share of steps with a joint at its torque limit. Also which joints cause the violations.
safe = no termination of any kind AND hard excess <= 0.005 rad AND no joint above its speed limit.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys

import torch

import robolab.tasks  # noqa: F401
import bagmimic  # noqa: F401
import bagcarry
import safemimic  # noqa: F401
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils.string import list_intersection
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli
from isaaclab_rl.entrypoints.backends import cli_args_rsl_rl as cli_args
from isaaclab_rl.entrypoints.common import add_common_play_args, apply_env_overrides, close_env, create_isaaclab_env, set_hydra_args
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, check_rsl_rl_version, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg

_t = bagcarry._t


def main(argv):
    p = argparse.ArgumentParser()
    add_common_play_args(p, agent_default="rsl_rl_cfg_entry_point", agent_help="agent cfg entry point")
    cli_args.add_rsl_rl_args(p)
    add_launcher_args(p)
    p.add_argument("--mode", choices=["clean", "randomized"], default="clean")
    p.add_argument("--out", required=True)
    p.add_argument("--tag", default="")
    reg = cli_args.register_external_tasks(argv)
    args, rem = setup_preset_cli(p, argv)
    set_hydra_args(list_intersection(rem, reg))
    ver = check_rsl_rl_version()
    env_cfg, agent_cfg = resolve_task_config(args.task, args.agent, play_mode=False)
    env_cfg.commands.motion.pose_range = {}
    env_cfg.commands.motion.velocity_range = {}
    env_cfg.commands.motion.joint_position_range = (0.0, 0.0)
    env_cfg.terminations.time_out = None
    if args.mode == "clean":
        env_cfg.events.randomize_push_robot = None
        env_cfg.observations.policy.enable_corruption = False
    with launch_simulation(env_cfg, args), contextlib.ExitStack() as cleanup:
        agent_cfg = handle_deprecated_rsl_rl_cfg(cli_args.update_rsl_rl_cfg(agent_cfg, args), ver)
        apply_env_overrides(args, env_cfg)
        env = create_isaaclab_env(args.task, env_cfg, args, convert_marl_to_single_agent=False)
        cleanup.callback(lambda: close_env(env))
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = create_rsl_rl_runner(env, agent_cfg)
        runner.load(args.checkpoint)
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        U = env.unwrapped
        c = U.command_manager.get_term("motion")
        robot = U.scene["robot"]
        c._adaptive_sampling = lambda ids: c.time_steps.__setitem__(ids, 0)
        U.reset()
        obs = env.get_observations()
        N, dev = U.num_envs, U.device
        T = int(c.motion.time_step_total) - 2
        tm = U.termination_manager
        names = list(robot.joint_names)
        J = len(names)
        alive = torch.ones(N, dtype=torch.bool, device=dev)
        real = torch.zeros(N, dtype=torch.bool, device=dev)
        why = {k: 0 for k in tm.active_terms}
        zero = lambda: torch.zeros(N, device=dev)
        hard_max, soft_max, vel_max = zero(), zero(), zero()
        hard_j = torch.zeros(N, J, dtype=torch.bool, device=dev); vel_j = torch.zeros_like(hard_j)
        sat_steps, steps = zero(), zero()
        end_step = torch.full((N,), -1, dtype=torch.long, device=dev)
        drift_at = {}  # reference frame -> mean horizontal anchor error over alive envs
        lim = _t(robot.data.joint_pos_limits); vlim = _t(robot.data.joint_vel_limits)
        try:
            elim = _t(robot.data.joint_effort_limits)
        except AttributeError:
            elim = None
        for j in range(T):
            with torch.inference_mode():
                obs, _, dones, _ = env.step(policy(obs))
            d = dones.bool() & alive
            for k in why:
                why[k] += int((d & tm.get_term(k).bool()).sum())
            real |= d & tm.get_term("real_fall").bool()
            end_step = torch.where(d, torch.full_like(end_step, j), end_step)
            if j % 50 == 0 and alive.any():
                e = (_t(c.anchor_pos_w)[:, :2] - _t(c.robot_anchor_pos_w)[:, :2]).norm(dim=-1)
                drift_at[j] = round(float(e[alive & ~d].mean()), 3) if (alive & ~d).any() else None
            alive &= ~d
            q = _t(robot.data.joint_pos); qd = _t(robot.data.joint_vel)
            hx = (lim[..., 0] - q).clamp(min=0) + (q - lim[..., 1]).clamp(min=0)
            vx = (qd.abs() - vlim).clamp(min=0)
            hard_max = torch.where(alive, torch.maximum(hard_max, hx.amax(-1)), hard_max)
            vel_max = torch.where(alive, torch.maximum(vel_max, vx.amax(-1)), vel_max)
            soft_max = torch.where(alive, torch.maximum(soft_max, bagcarry.joint_soft_limit(U)), soft_max)
            hard_j |= alive[:, None] & (hx > 0.005); vel_j |= alive[:, None] & (vx > 0)
            if elim is not None:
                tau = _t(robot.data.computed_torque)
                sat_steps += (alive & (tau.abs() >= elim * 0.999).any(-1)).float()
            steps += alive.float()
        safe = alive & (hard_max <= 0.005) & (vel_max <= 0)
        f = lambda x: f"{int(x.sum())}/{N}"
        qn = lambda x, p: round(float(x.quantile(p)), 3)
        res = dict(task=args.task, motion=os.environ.get("HCR_SAFE_MOTION", "new"), mode=args.mode,
                   checkpoint=args.checkpoint, num_envs=N, steps=T,
                   safe=f(safe), no_termination=f(alive), no_real_fall=f(~real),
                   terminations={k: v for k, v in why.items() if v},
                   no_hard_joint_limit=f(hard_max <= 0.005), no_soft_joint_limit=f(soft_max <= 0),
                   no_joint_vel_over_limit=f(vel_max <= 0),
                   hard_excess_rad=dict(p50=qn(hard_max, 0.5), p90=qn(hard_max, 0.9), max=qn(hard_max, 1.0)),
                   vel_excess_rad_s=dict(p50=qn(vel_max, 0.5), p90=qn(vel_max, 0.9), max=qn(vel_max, 1.0)),
                   envs_over_hard_limit_by_joint={names[i]: int(hard_j[:, i].sum()) for i in range(J) if hard_j[:, i].any()},
                   envs_over_speed_limit_by_joint={names[i]: int(vel_j[:, i].sum()) for i in range(J) if vel_j[:, i].any()},
                   termination_frame_hist={f"{b*100}-{b*100+99}": int(((end_step // 100) == b).sum()) for b in range(T // 100 + 1) if ((end_step // 100) == b).any()},
                   mean_xy_drift_m_alive_by_frame=drift_at,
                   torque_saturated_step_share=(qn(sat_steps / steps.clamp(min=1), 0.5) if elim is not None else None))
        os.makedirs(args.out, exist_ok=True)
        tag = args.tag or f"{res['motion']}_{args.mode}"
        json.dump(res, open(os.path.join(args.out, f"safe_{tag}.json"), "w"), indent=2)
        print("RESULT", json.dumps(res))


if __name__ == "__main__":
    main(sys.argv[1:])
