"""Gate-4 evaluation: full clip from frame 0 with a FIXED bag mass.

    PYTHONPATH=~/hcr/sim/step3_train:~/hcr/sim/step4_bag python ~/hcr/sim/step4_bag/eval_bagcarry.py \
        --task=RPO-BagCarry --num_envs=64 --viz=none --checkpoint=<model.pt> --mass=1.0 --mode=clean|randomized --out=<dir>

Per env: fell (non-timeout termination other than bag_dropped is still counted as a failure), max bag height in
the carry window, bag hooked (handle within 3 cm of the throat at mid-carry), final bag state (upright, on the
floor, distance to the set-down spot). Success = no fall AND lifted >= 10 cm AND placed upright within a 0.4 m
square (|dx|,|dy| <= 0.2 m) AND robot standing at the end. Saves env 0's robot + bag trajectory for rendering.

v11: "safe" = no fall of any kind, no hard joint position limit (> 0.005 rad), no joint speed above its limit;
"gentle_success" = success AND safe AND calm bag (tilt while carried <= 20 deg, landing <= 0.5 m/s, bag still
(<= 0.2 m/s) after the release). The old "success" counted bags flung off the hook that landed upright.

v9 (retry): the reference clock can rewind (retries) and hold (gave up), so the loop runs in real time until every
env has finished the clip, given up and stood for 1 s, or fallen. Extra results: pickups confirmed, attempts used,
gave up, bag pushed > 5 cm while not on the hook.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys

import numpy as np
import torch

import robolab.tasks  # noqa: F401
import bagmimic  # noqa: F401
import bagcarry
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils.string import list_intersection
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli
from isaaclab_rl.entrypoints.backends import cli_args_rsl_rl as cli_args
from isaaclab_rl.entrypoints.common import add_common_play_args, apply_env_overrides, close_env, create_isaaclab_env, set_hydra_args
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, check_rsl_rl_version, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg

F = bagcarry.F
fr = bagcarry.fr


def main(argv):
    p = argparse.ArgumentParser()
    add_common_play_args(p, agent_default="rsl_rl_cfg_entry_point", agent_help="agent cfg entry point")
    cli_args.add_rsl_rl_args(p)
    add_launcher_args(p)
    p.add_argument("--mode", choices=["clean", "randomized"], default="clean")
    p.add_argument("--mass", type=float, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--start", choices=["zero", "lift"], default="zero",
                   help="lift: start at the lift frame with the bag already on the robot's hook (carry + set-down only)")
    reg = cli_args.register_external_tasks(argv)
    args, rem = setup_preset_cli(p, argv)
    set_hydra_args(list_intersection(rem, reg))
    ver = check_rsl_rl_version()
    env_cfg, agent_cfg = resolve_task_config(args.task, args.agent, play_mode=False)
    env_cfg.commands.motion.pose_range = {}
    env_cfg.commands.motion.velocity_range = {}
    env_cfg.commands.motion.joint_position_range = (0.0, 0.0)
    env_cfg.events.bag_mass.params["mass_distribution_params"] = (args.mass, args.mass)
    env_cfg.terminations.bag_dropped = None          # keep running after a drop so the failure is visible
    env_cfg.terminations.motion_done = None          # v9: the loop below decides when each env is finished
    env_cfg.terminations.gave_up_done = None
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

        s0 = 0 if args.start == "zero" else c.hang_from     # v9b: first frame with the bag clear of the floor

        def start_at_zero(ids):
            c.time_steps[ids] = s0
        c._adaptive_sampling = start_at_zero
        U.reset()
        obs = env.get_observations()
        N = U.num_envs
        T = int(U.max_episode_length) - 2            # real-time steps (retries make episodes longer than the clip)
        org = U.scene.env_origins
        alive = torch.ones(N, dtype=torch.bool, device=U.device)
        fell_at = torch.full((N,), -1, dtype=torch.long, device=U.device)
        max_h = torch.zeros(N, device=U.device)
        hooked_mid = torch.zeros(N, dtype=torch.bool, device=U.device)
        seen_mid = torch.zeros(N, dtype=torch.bool, device=U.device)
        pushed = torch.zeros(N, device=U.device)      # max bag slide on the floor while not on the hook
        mid = (F["lift"] + F["place_min"]) // 2
        # v11: safety + calm-bag metrics
        z = lambda: torch.zeros(N, device=U.device)
        real_fell = torch.zeros(N, dtype=torch.bool, device=U.device)
        hard_max, soft_max, vel_max = z(), z(), z()       # worst joint-limit excess per env [rad, rad, rad/s]
        tilt_max, swing_max, land_max, after_max = z(), z(), z(), z()
        traj = {k: [] for k in ("t", "frame", "root_pos", "root_quat_wxyz", "joint_pos", "bag_pos", "bag_quat_wxyz",
                                "bag_height", "hook_bar_dist")}
        for j in range(T):
            with torch.inference_mode():
                obs, _, dones, extras = env.step(policy(obs))
            k = c.time_steps
            to = extras.get("time_outs", torch.zeros_like(dones)).bool()
            fell = dones.bool() & ~to & alive
            fell_at[fell] = j
            real_fell |= fell & U.termination_manager.get_term("real_fall").bool()
            alive &= ~dones.bool()
            h = c.bag_height
            win = (k >= F["lift"] + fr(20)) & (k < F["place_min"] - fr(20)) & c.confirmed
            h_up = torch.where(win & (c.bag_up_z > 0.8), h, torch.zeros_like(h))     # tipped bags do not count
            max_h = torch.where(alive, torch.maximum(max_h, h_up), max_h)
            at_mid = (k == mid) & ~seen_mid
            hooked_mid |= at_mid & alive & ((c.robot_throat_w - c.bar_w).norm(dim=-1) < 0.05)   # v10: 3 -> 5 cm (= the task's pickup check)
            seen_mid |= at_mid
            upd = lambda acc, v, m=alive: torch.where(m, torch.maximum(acc, v), acc)
            hard_max = upd(hard_max, bagcarry.joint_hard_limit(U))
            soft_max = upd(soft_max, bagcarry.joint_soft_limit(U))
            vel_max = upd(vel_max, bagcarry.joint_vel_over(U, 1.0))
            hk = alive & bagcarry._hooked(c)
            tilt_max = upd(tilt_max, torch.rad2deg(torch.acos(c.bag_up_z.clamp(-1, 1))), hk)
            swing_max = upd(swing_max, bagcarry._t(c.bag.data.root_ang_vel_w)[:, :2].norm(dim=-1), hk)
            land_max = upd(land_max, bagcarry.bag_hard_landing(U) + 0.15 * (bagcarry.bag_hard_landing(U) > 0))
            aft = alive & (k >= F["release"] + fr(25))
            after_max = upd(after_max, bagcarry._t(c.bag.data.root_lin_vel_w).norm(dim=-1), aft)
            slide = (c.bag_pos_w[:, :2] - c.bag_spawn_xy).norm(dim=-1)
            pushed = torch.where(alive & ~c.confirmed & (h < 0.02), torch.maximum(pushed, slide), pushed)
            # all envs are recorded; the first successful env (else env 0) is saved for rendering
            q = robot.data.root_quat_w.torch.cpu().numpy(); bq = c.bag_quat_w.cpu().numpy()
            traj["t"].append(j * U.step_dt)
            traj["frame"].append(k.cpu().numpy().copy())
            traj["root_pos"].append((robot.data.root_pos_w.torch - org).cpu().numpy())
            traj["root_quat_wxyz"].append(q[:, [3, 0, 1, 2]])
            traj["joint_pos"].append(robot.data.joint_pos.torch.cpu().numpy())
            traj["bag_pos"].append((c.bag_pos_w - org).cpu().numpy())
            traj["bag_quat_wxyz"].append(bq[:, [3, 0, 1, 2]])
            traj["bag_height"].append(h.cpu().numpy())
            traj["hook_bar_dist"].append((c.robot_throat_w - c.bar_w).norm(dim=-1).cpu().numpy())
            finished = ~alive | (c.clip_done & (c.hold_steps >= 5)) | (c.gave_up & (c.hold_steps >= 50))
            if bool(finished.all()):
                break
        dxy = c.bag_pos_w[:, :2] - org[:, :2] - c.drop_pos[:2]
        placed = (c.bag_up_z > 0.9) & (c.bag_height < 0.03) & (dxy.abs() <= 0.2).all(-1)
        standing = robot.data.root_pos_w.torch[:, 2] - org[:, 2] > 0.5
        lifted = max_h >= 0.10
        success = alive & lifted & placed & standing
        # v11: safety = no fall of any kind, no hard position limit (> 0.005 rad), no velocity above the limit
        safe = alive & (hard_max <= 0.005) & (vel_max <= 0.0)
        calm = (tilt_max <= 20.0) & (land_max <= 0.5) & (after_max <= 0.2)
        gentle = success & safe & calm
        q = lambda x, p: round(float(x.quantile(p)), 3)
        f = lambda x: f"{int(x.sum())}/{N}"
        res = dict(start=args.start, mode=args.mode, mass_kg=args.mass, checkpoint=args.checkpoint, num_envs=N,
                   success=f(success), gentle_success=f(gentle), safe=f(safe), no_fall=f(alive),
                   no_real_fall=f(~real_fell), no_hard_joint_limit=f(hard_max <= 0.005),
                   no_soft_joint_limit=f(soft_max <= 0.0), no_joint_vel_over_limit=f(vel_max <= 0.0),
                   calm_bag=f(calm), bag_tilt_carry_deg=dict(median=q(tilt_max, 0.5), p90=q(tilt_max, 0.9)),
                   bag_swing_rate_rad_s=dict(median=q(swing_max, 0.5), p90=q(swing_max, 0.9)),
                   bag_landing_speed_m_s=dict(median=q(land_max, 0.5), p90=q(land_max, 0.9)),
                   bag_speed_after_release_m_s=dict(median=q(after_max, 0.5), p90=q(after_max, 0.9)),
                   joint_hard_excess_rad_p90=q(hard_max, 0.9), joint_vel_excess_rad_s_p90=q(vel_max, 0.9), hooked_mid_carry=f(hooked_mid), lifted_10cm=f(lifted),
                   placed_upright_in_square=f(placed), standing_at_end=f(standing),
                   max_bag_height_m=dict(median=round(float(max_h.median()), 3), p10=round(float(max_h.quantile(0.1)), 3)),
                   pickup_confirmed=f(c.confirmed), gave_up=f(c.gave_up), finished_clip=f(c.clip_done),
                   attempts_used_by_successes={str(a): int(((c.attempt == a) & success).sum()) for a in range(6)},
                   bag_pushed_5cm_before_pickup=f(pushed > 0.05), steps_run=j + 1,
                   drop_dist_m_median=round(float(dxy.norm(dim=-1).median()), 3),
                   fall_times_s=sorted(round(float(x) * U.step_dt, 2) for x in fell_at[fell_at >= 0].tolist())[:30])
        os.makedirs(args.out, exist_ok=True)
        tag = f"{args.mode}_{args.mass:g}kg" + ("_carry" if args.start == "lift" else "")
        json.dump(res, open(os.path.join(args.out, f"eval_{tag}.json"), "w"), indent=2)
        # HCR_SAVE picks which env's trajectory is saved: success (default), slip (hooked, lost before mid-carry),
        # gaveup (all retries missed), fell
        kind = os.environ.get("HCR_SAVE", "success")
        pick = dict(success=success, slip=c.confirmed & ~hooked_mid & alive & ~success, gaveup=c.gave_up & alive,
                    fell=~alive)[kind]
        ok = torch.nonzero(pick).flatten().tolist(); e = ok[0] if ok else 0
        res["saved_env"] = e; res["saved_env_success"] = bool(success[e]); res["saved_kind"] = kind if ok else "none"
        if kind != "success": tag += f"_{kind}"
        json.dump(res, open(os.path.join(args.out, f"eval_{tag}.json"), "w"), indent=2)
        np.savez_compressed(os.path.join(args.out, f"traj_env0_{tag}.npz"), joint_names=np.array(robot.joint_names),
                            saved_env=e, **{k: (np.array(v) if k == "t" else np.array(v)[:, e]) for k, v in traj.items()})
        print("RESULT", json.dumps(res))


if __name__ == "__main__":
    main(sys.argv[1:])
