# Step 4: Bag + bag-mass randomization + domain randomization (design, in progress)

Approved to start right after step 3 finishes (user, 2026-11-17).

## Why step 4 needs task rewards, not just a bag

Your video shows a hand grasping a handle, not a hook. Replaying the reference motion with a handle placed in
front of the robot:
- The hook comes down almost vertically (27 cm in the last 1.2 s before pickup), so a handle where the hook
  bottoms out is hit from above.
- A search over 1,485 handle placements (position ±5 cm, height +0–4 cm, yaw ±30°) found only **6** that the
  reference hook path threads (clear on the way down, seated on the lift), with **4 mm** clearance.
- The step 3 policy places the hook ≈ 13 cm from the reference at pickup (mostly whole-body lag), so tracking
  alone won't hook reliably. The policy has to learn to hook, which is what the task rewards below are for.

## Bag model (`sim/step4_bag/make_bag.py` → `assets/bag.urdf`, `bag_placement.json`)

- Box 0.30 × 0.12 × 0.24 m, two handle posts and a crossbar (radius 6 mm, 12 cm wide) with the bar at
  **0.362 m**, matching the step 2 agreement (handle ≈ 0.35 m).
- Pickup placement = best of the 6 candidates (yaw +30° from the hook's bar axis, 3.5 cm above the throat's
  lowest point). Robot-vs-bag clearance along the reference approach: hook 4 mm, knees/feet ≥ 3 cm.
- Set-down spot = under the hook at the reference set-down (1.6 m from pickup). The release lets the bag drop ≈ 7 cm.
- Phase frames (50 Hz): lift **272** (5.44 s), set-down **665** (13.30 s), release **676** (13.52 s).
- Isaac Lab 3.0's URDF importer always builds an articulation, so the bag is a **0-joint articulation**.

## Task `RPO-BagCarry` (`sim/step4_bag/bagcarry`)

- Everything from step 3 (`RPO-BagMimic`: tracking rewards, walking fix, robolab's domain randomization)
  plus:
- **Bag at every reset in the state matching the sampled clip time:** on the floor (start), hanging from
  the reference hook (carry), or on the floor (after release).
- **Bag mass uniform 0.5–2.0 kg**, sampled per environment at startup (4,096 envs cover the range).
- **Domain randomization already in robolab's task, kept:** ground friction 0.3–1.6, link mass ×0.8–1.2,
  torso mass ±1 kg, torso/base COM ±3–5.5 cm, motor stiffness/damping ×0.8–1.2, armature ×0.8–1.2,
  default joint offsets ±0.01 rad, random pushes (≤ 0.5 m/s every 1–3 s), observation noise, actuator delay
  (DelayedPD).
- **New rewards:** hook-to-handle distance (std 5 cm, from 1.2 s before lift to release); bag lifted
  (height/15 cm, during the carry); bag placed upright near the set-down spot (after release); penalty for
  knocking the bag over before the lift.
- **New termination:** bag back on the floor in mid-carry (dropped).
- **Observations unchanged** (proprioception + motion command), so training resumes from the step 3
  checkpoint and the policy only needs encoders + IMU on the robot.

## Verified on the VM (`check_bag.py`, 4 envs, robot holding reference joint targets, no policy)

Bag spawns in all three phases. A hanging bag stays seated on the hook (handle 1–14 mm from the throat) while
the arm moves and the robot falls. Random masses: 0.68 / 0.56 / 1.45 / 0.72 kg.

## Evaluation plan

Full clip from frame 0 at **0.5, 1.0, 1.5, 2.0 kg** and **1.25 kg** (inside the training range, so an
interpolation test as in the contract), clean and with training randomization. Success = hooked and lifted
≥ 10 cm during the carry, bag set down upright within 0.4 m of the spot, robot standing at the end, no fall.

## Run v1 (00:54–01:14 UTC, stopped at iteration ≈ 15550)

Resumed from the final step 3 policy (`model_14999.pt`). After ≈ 550 iterations:
- 84–94% of episodes ended in `bag_dropped`; mean episode 115 → 200 steps (step 3: ≈ 990).
- Body tracking error rose from 4.1 to 7.5 cm, and the fine hook reward fell (0.021 → 0.008).
- Frame-0 test at 1 kg (`results/early_15400/`): 0/64 hooked. At pickup the torso was 45 cm to the side of the
  reference, and the hook was never closer than 45 cm to the handle (step 3 alone: 25–30 cm).

Causes found:
1. **Spawn bug:** a hanging bag was placed on the *reference* hook, but the robot starts at the reference
   pose plus training noise (root ±5 cm, joints ±0.1 rad, initial velocity), so most hanging bags spawned off
   the real hook and fell immediately.
2. **Termination too strict:** any episode that hadn't hooked the bag ended 1 s after the lift, which cut
   off the rest of the clip and its tracking reward, so walking quality dropped.
3. **No gradient toward the handle:** with a 5 cm kernel, the hook reward is ≈ 0 at 25 cm.

## Run v2 (from 01:14 UTC, again resumed from `model_14999.pt`)

- Hanging bags spawn on the robot's actual hook; forward kinematics is refreshed after the reset.
- `bag_dropped` fires only if the bag was carried (≥ 5 cm) earlier in the episode.
- New `hook_to_handle_coarse` reward: std 25 cm, weight 1, from 2 s before the lift to 0.4 s after.
- Everything else unchanged.

## Run v2 → v3: the policy gets the fixed bag position (user decision; v3 started 01:37 UTC)

v2 after ≈ 400 iterations: carrying improved a lot (mean episode 520 steps, hook and lift rewards ×10 vs v1), but
pickup from the floor didn't. Frame-0 test at 1 kg (`results/v2_15400/`): 0/64 hooked, closest hook–handle
approach 35 cm, and early anchor terminations at 2–4 s.

Root problem: the policy was **blind** (joints + IMU only). Even the best step 3 policy is 10–15 cm from the
reference at pickup, and the hook must land within a few cm of the handle.

**User decision:** the bag and the robot always start at fixed positions (bag ≈ 1 m in front), so give the robot
the bag's position.

v3 implementation:
- New observation `target_handle_b` (policy + critic): the handle position, in the robot torso frame, for the
  current target. Before the lift that is the pickup handle; afterwards it is the set-down spot (handle height).
  Both are fixed points relative to the start, so on hardware this needs **odometry (leg kinematics + IMU) + the
  known placement**, with no camera or bag sensing.
- Odometry error in training: a per-episode constant offset of ±3 cm in x and y, plus ±1 cm per-step noise.
- The new term is appended last. `pad_checkpoint.py` adds zero input weights (actor 121 → 124, critic
  340 → 343, plus Adam buffers), so v3 starts exactly from the step 3 policy.
- All v2 fixes kept. Started at 01:37 UTC with 5000 iterations (`swap_step4_run.sh v3`).

## Run v3 → v4: knocked-over bags were being rewarded (v4 started 02:20 UTC)

v3 frame-0 tests at 1 kg:

| Checkpoint | No fall | Hooked | Closest hook–handle | Bag "max height" (median) |
|---|---|---|---|---|
| v3 @ 15400 | 61/64 | 0/64 | 20 cm | 6.9 cm |
| v3 @ 16200 | **64/64** | 0/64 | – | 6.6 cm |

Video at 15400 (`results/v3_15600/`): the robot squats about 20 cm short of the bag. The "lifted" ≈ 6 cm was the
bag **knocked onto its side** (its origin is then ≈ 6 cm up). That earned `bag_lifted` reward (6/15) and set the
`was_lifted` flag. A reward loophole.

v4 changes (resumed from v3 @ 16200, which has the same observations; 3000 more iterations):
- `bag_lifted` counts only while the bag is upright (`up_z > 0.8`); so does `was_lifted` for the drop
  termination.
- `bag_knocked_over` (tipped, `up_z < 0.7`) is penalised during the whole clip, weight −1 → **−3**.
- `eval_bagcarry.py`: max bag height counts only an upright bag.

## Run v4 → v5: hook under the handle, not onto it (v5 started 02:47 UTC)

v4 @ 16800, frame-0 test at 1 kg: 62/64 no fall, **0/64 hooked**; upright bag max height 3.5 cm (median), and
the knocked-over penalty was still large in training. Diagnosis: before the lift, the hook reward pulled the
throat onto the bar itself. An upward-opening hook that goes for the bar from above presses the handle down and
tips the bag.

v5 (resumed from v4 @ 17000, 2200 more iterations):
- New `hook_under_handle`: target 4 cm **below** the bar (inside the handle loop; the box top is 8 cm lower).
  std 5 cm, weight 2, from 1.2 s before the lift until just after it.
- The coarse approach term (std 25 cm) now targets the same under-bar point.
- `hook_to_handle` (seated on the bar) now applies only from the lift to the release.

## v5 result and where the hook actually goes (stopped 03:17 UTC at iteration 17934)

v5 @ 17600, frame-0 test at 1 kg: **64/64 no fall**, 0/64 hooked; the `hook_under_handle` reward was 0.0000
throughout training.

`measure_hook.py` (v5 @ 17800, frame 0, bag moved out of the way, all 64 envs). Policy hook minus reference
hook:

| Frame | Clean: mean offset (x, y, z) | Clean: spread p90 | Randomized: spread p90 |
|---|---|---|---|
| pickup_min 254 | (0.40, 0.33, 0.12) m | 0.20 m | 0.29 m |
| lift 272 | (0.34, 0.31, 0.08) m | 0.22 m | 0.32 m |
| release 676 | (0.34, −0.01, −0.09) m | 0.12 m | 0.22 m |

Two conclusions:
1. **The bag-carry policy moved away from the bag.** Its hook is ≈ 45 cm from the reference at pickup (step 3
   alone: 11 cm). The tipping penalty taught it to avoid the bag, because a successful hook was never found.
2. **Moving the bag to where the policy goes would not fix it.** Even in clean mode (only the per-env physics
   randomization: masses, friction, motor gains), the hook position varies by 20 cm (p90) between envs. A
   rigid handle needs a few cm.

Hooking a handle from the floor with this reward design does not emerge. Carrying a bag that is already on the
hook does work in training (hook_to_handle and bag_lifted rewards are high), so that part was measured on its
own: `eval_bagcarry.py --start=lift` starts at the lift frame with the bag already on the robot's hook.

## Carry-only results (v5 @ 17800, `--start=lift`, bag on the robot's hook at 5.44 s, 64 envs per row)

| Mode | Mass | No fall | Lifted ≥ 10 cm (upright) | Hooked at mid-carry (≤ 3 cm) | Max bag height (median) | Set down in the 0.4 m square |
|---|---|---|---|---|---|---|
| clean | 0.5 kg | 64/64 | **64/64** | 52/64 | 21.5 cm | 0/64 |
| clean | 1.0 kg | 64/64 | **64/64** | 54/64 | 21.4 cm | 0/64 |
| clean | 1.25 kg (held out) | 64/64 | **64/64** | 49/64 | 21.4 cm | 0/64 |
| clean | 1.5 kg | 64/64 | **64/64** | 43/64 | 21.4 cm | 0/64 |
| clean | 2.0 kg | 64/64 | **64/64** | 44/64 | 20.3 cm | 0/64 |
| randomized | 0.5 kg | 64/64 | **64/64** | 47/64 | 23.4 cm | 1/64 |
| randomized | 1.25 kg | 63/64 | **64/64** | 49/64 | 23.3 cm | 2/64 |
| randomized | 2.0 kg | 62/64 | **64/64** | 39/64 | 22.0 cm | 0/64 |

- **Carrying works across 0.5–2 kg, with domain randomization:** every bag is carried, ≥ 97% of runs don't fall,
  and the bag stays on the hook. ("Hooked" < 64 means the handle slid along the hook by more than 3 cm, not
  that it fell off.) The policy carries with the arm lowered at its side instead of raised as in the reference.
- **Set-down fails:** the robot lowers the bag to ≈ 4 cm above the floor about 23 cm from the spot, but the
  upward-opening hook never comes out of the handle. It then walks back still carrying the bag (the
  reference walks back after the set-down).
- Videos: `results/carry_v5_17800/carry_clean_{1kg,2kg}.mp4`.

## Step 4 status

| Part of the task | Status |
|---|---|
| Walk the clip without falling, with domain randomization | ✅ (step 3 policy; step 4 keeps it: 64/64 from frame 0) |
| Carry a 0.5–2 kg bag, including the held-out 1.25 kg | ✅ (64/64 lifted, ≤ 2/64 falls) |
| Pick the bag up from the floor | ❌ 0/64 (v1–v5) |
| Release the bag at the set-down spot | ❌ the hook does not let go |

Both failures are about **getting the hook into and out of the handle**. The reference motion comes from a
human hand (grasp → lift, set down → open the hand), and a hook can't copy the "close/open hand" part. The
reference hook comes straight down onto the handle and never moves out of it.

## v6: hook-edited reference motion (user chose option 1, 2026-11-18)

Both failures (pickup 0/64, release never happens) come from the reference: a human hand grabs the handle and
opens to let go, and the retargeted hook copies neither. New script `motion/step2_gmr/hook_edit.py` edits the step
2 motion (no new video, no re-retargeting):

**Hook geometry used:** a "C" that opens up, in the forearm x-z plane. The tip is ≈ 2.3 cm above the seat and
3 cm in front of it. The handle bar lies along the forearm's y axis. To go under the bar, the throat must be
≥ 3.5 cm below it; the plan uses 5 cm.

**Edit (IK with mink on a throat site; only the waist and right arm move; base, legs and left arm keep the
reference):**

| Phase | Frames (50 Hz) | Hook throat |
|---|---|---|
| pickup approach | 204 → 238 | from the reference to 10 cm **behind** the bar, 5 cm **below** it |
| slide under | 238 → 258 | forward along the forearm until under the bar |
| seat / lift | 258 → 272 | up until the bar rests in the seat (2.1 cm above the throat) |
| rejoin | 272 → 310 | decaying offset back onto the reference lift |
| lower | 615 → 672 | down until the bag stands on the floor |
| drop out of the seat | 672 → 692 | 3 cm further down (5 cm under the bar) |
| pull back | 692 → 715 | 9 cm back along the forearm, so the tip clears the bar |
| rise behind | 715 → 735 | 10 cm above the bar, still behind it |
| rejoin | 735 → 770 | back onto the reference |

Supporting changes:
- **Time warp:** in the reference the person stands straight up after the set-down (hips +28 cm in 0.5 s), so the
  hook couldn't stay down to unhook. Frames 655–675 (the bottom of the squat) play 4× slower: +60 frames, so the
  clip is now 910 frames (18.2 s); episodes are still 20 s.
- **Set-down spot:** 33 cm in front of the right shoulder (horizontally), so the arm can reach 5 cm under the bar
  and the bag clears the thighs.
- **Pickup spot:** under the reference throat at its lowest point. The bar axis is the forearm's y axis (v1–v5
  used a +30° yaw from the 1485-placement search).
- **IK details:** continuity regularization (each frame stays near the previous one: no arm-branch flips). At the
  end of each edit, a 30-frame joint crossfade back to the reference.

**Checks (`results/IMG_0531_hook/hook_edit_report.json`):**
- Throat on every waypoint within 0.2 mm; worst frame 2.9 cm, inside the end crossfade (bag hanging or
  already released).
- Max joint speed 6.05 rad/s, the same as the original clip. Inside the 0.9 soft limits.
- Robot–bag clearance: pickup ≥ **7 mm** (hook vs bar while sliding under); set-down ≥ **2.2 cm**.
- Converted to `bag_pickup_IMG_0531_hook.npz` with `to_robolab.py`: FK error 1 mm.
- Video: `motion/step2_gmr/results/IMG_0531_hook/hook_edit_reference.mp4` (two close-up views, kinematic bag).

`bag_placement.json` v2 (v1 kept as `bag_placement_v1.json`): pickup_min 258, lift 272, place_min 672
(touch), release 715 (hook out), total 911 (training clip 910).

**Task v6 (`RPO-BagCarry`):**
- Uses the edited motion.
- The bag stands at the set-down spot from `place_min` (touch) on.
- `hook_to_handle` (seated) applies from lift to touch.
- The v5 under-bar terms are replaced by `hook_to_ref`: hook throat to the **reference** throat, absolute
  (std 4 cm, weight 2, plus a coarse std 20 cm, weight 1), in the engage window (lift − 70 … lift + 10) and the
  release window (touch − 10 … release + 20). The bag sits exactly where the edited reference engages it, so
  following the reference hook path there threads and releases the handle.
- Knocked-over penalty back to −1.
- Training restarts from the **step 3 policy** (padded), not v5, which had learned to keep away from the bag.
- v6 started 06:38 UTC from `step3_final_padded.pt` (5000 iterations). The env config confirms
  `bag_pickup_IMG_0531_hook.npz`. Fixed in `swap_step4_run.sh`: with no previous run the saved PID was 0, and
  `kill 0` killed the script's own process group (and the SSH session).

### v6 progress (frame-0 and carry-only tests, 1 kg, clean, 64 envs)

| Checkpoint | From frame 0: hooked / success | From the lift: success (carry + set down + unhook) | Hook at the lift vs the bar (along the forearm) |
|---|---|---|---|
| 15800 | 0 / 0 | – | 37 cm short |
| 17200 | 0 / 0 | **12/64** (v5: 0/64), 64/64 no fall | **8.5 cm short**, correct height, 1.5 cm sideways |

- Release works: from the lift, the policy sets the bag down upright in the square and unhooks in 12/64 runs.
- Pickup: the hook does the behind → under → up manoeuvre at the right height but stops short. The body is
  ≈ 20 cm behind the reference, and the arm makes up most of that.
| 18600 | 0 / 0 (first lift ≥ 10 cm: 1/64) | **21/64**, 64/64 no fall | – |

**v7** (automatic continuation, `vm_chain_v6_to_v7.sh`): when v6 ends at iteration 19999, resume from its last
checkpoint for 4000 more iterations, with extra engage-window weight (`hook_to_ref_engage` std 4 cm, weight 4;
`hook_to_ref_engage_coarse` std 12 cm, weight 2). Everything else as v6.
| **19998 (v6 final)** | 1/64 hooked / **1/64 full success** (pick up → carry → set down upright → unhook) | **28/64**, 64/64 no fall | – |

v7 started automatically at 09:20 UTC (resumed from 19998, 4000 iterations). `eval_bagcarry.py` now records all
envs and saves the first *successful* env's trajectory for rendering (key `saved_env`).
| v7 @ 21600 | 1/64 hooked, 4/64 lifted / **2/64 full success** | **45/64**, 64/64 no fall, set-down 14 cm from the spot (median) | hook vs reference at slide-under: 5.2 cm mean, 5 cm std |

`measure_hook.py` (v7 @ 21600, clean, bag removed): hook minus reference hook. At slide-under (frame 258),
(5.2, 1.8, −0.1) cm mean, p90 spread 7 cm. At the lift, 3.7 cm mean, spread 8.4 cm. At the release, ≈ 0, spread
4 cm. The pickup capture region of the handle is a few cm: the hook must pass between the posts at ±6 cm (hook
half-width 2 cm + post radius 6 mm leaves ±3.4 cm) and stay ≥ 1.5 cm under the bar.

Video of the first full success: `results/v7_21600/full_task_success_1kg.mp4`.

**v7 crash and resume (10:18 UTC):** at iteration ≈ 21710, rsl_rl stopped with "observation group 'policy'
contains NaN": one of 4096 envs blew up physically. Added the termination `sim_unstable`: non-finite
robot/bag state, |joint vel| > 100 rad/s, bag speed > 20 m/s, or bag > 50 m away. Termination resets the env
before observations are computed. Resumed from `model_21600.pt` for 2400 iterations (v7b, 10:20 UTC).
`vm_eval_final.sh` then runs the gate-4 test matrix on the last checkpoint and shuts the VM down.

## Step 4 final result (v7b @ 23400)

**v7b crash:** at iteration 23476 rsl_rl stopped again, this time with "rewards contain NaN". The training NaN
check runs before the env reset, so `sim_unstable` does not catch a reward that is already NaN. The last
checkpoint, `model_23400.pt`, was evaluated (`vm_eval_final.sh`, 11:23–11:41 UTC). The VM was stopped at 11:43 UTC.
Checkpoint saved locally at `~/hcr_ckpt/step4_v7b_23400.pt` (not in git). For any further training: put
`nan_to_num` on the bag reward terms.

Test matrix (`results/v7_final/`): 64 envs per cell. "Randomized" = training domain randomization (pushes,
friction, mass/COM, observation noise, odometry drift). Success = bag lifted ≥ 10 cm, carried, set down upright
inside the square, hook out, robot standing.

**Full task from frame 0** (stand → hook bag → carry → set down → unhook):

| Bag mass | Clean: success / no fall / lifted | Randomized: success / no fall / lifted |
|---|---|---|
| 0.5 kg | 13 / 64 / 14 | 15 / 63 / 17 |
| 1.0 kg | 10 / 64 / 13 | 9 / 64 / 13 |
| 1.25 kg | 10 / 64 / 12 | 10 / 63 / 12 |
| 1.5 kg | 12 / 63 / 17 | 8 / 62 / 10 |
| 2.0 kg | 11 / 63 / 15 | 11 / 62 / 17 |
| **All** | **56/320 (17.5%)**, 318/320 no fall | **53/320 (16.6%)**, 314/320 no fall |

**From the lift** (bag already on the hook; tests carry + set down + unhook):

| Bag mass | Clean: success / no fall / set-down distance (median) | Randomized: success / no fall / set-down distance |
|---|---|---|
| 0.5 kg | 50 / 64 / 0.11 m | 38 / 64 / 0.13 m |
| 1.0 kg | 48 / 64 / 0.09 m | 43 / 64 / 0.12 m |
| 1.25 kg | 51 / 64 / 0.09 m | 50 / 64 / 0.09 m |
| 1.5 kg | 55 / 64 / 0.08 m | 39 / 64 / 0.17 m |
| 2.0 kg | 46 / 64 / 0.08 m | 40 / 64 / 0.12 m |
| **All** | **250/320 (78%)**, 320/320 no fall | **210/320 (66%)**, 320/320 no fall |

Findings:
- Mass has little effect between 0.5 and 2 kg. Falls are rare (≤ 3/64 in any cell; none once the bag is hooked).
- Once the bag is on the hook, carry, set-down and unhook work in about 3 of 4 runs.
- **The bottleneck is the pickup.** Only 12–17/64 runs get the hook under the bar. Almost every lifted bag
  is then placed (e.g. 2 kg clean: 15 lifted → 11 success). The hook's error at slide-under (≈ 5 cm with ≈ 7 cm
  spread at 21600) is larger than the handle's capture region (±3.4 cm sideways between the posts).
- Most likely ways to improve pickup: a wider/softer handle that matches the real bag (the sim handle is a rigid
  12 cm bar); more training focused on the engage window; or a closed-loop correction from the bag-relative
  observation.

Videos (successful envs, `results/v7_final/`): `full_task_clean_0.5kg.mp4`, `full_task_clean_1kg.mp4`,
`full_task_clean_2kg.mp4`, `full_task_randomized_2kg.mp4`.

## v8: more pickup training (user request, 2026-11-18 evening)

The user chose to keep training the pickup on the current simulated bag, then adapt to a new, more representative
bag (a box with a rigid handle, measured by the user) over the weekend. Notes from that discussion:
- A Whole Foods paper bag: 35 cm tall × 30 cm wide, handle 9 × 9 cm (floppy paper). A 9 cm opening leaves the hook
  ±1.9 cm sideways (sim handle ±3.4 cm); at the measured ±3 cm sideways spread that is about half the
  attempts vs about 3/4, so the estimate is ≈ 1 in 10 full successes. The user will look for a box with a rigid
  handle (ideally ≥ 20 cm wide, ~36 cm top height, ≥ 6–8 cm open space under the bar).

Changes (`bagcarry/__init__.py`, resumed from v7b `model_23400.pt`, 2500 iterations, started 20:03 UTC):
- **NaN-safe rewards:** `RewardManager.compute` is wrapped with `nan_to_num`. Isaac Lab computes rewards after
  terminations but before resets, so an env that blows up gives one NaN reward before `sim_unstable` resets it
  (v7b crash at 23476).
- **Pickup-focused start sampling:** 35% of resets start at frames 152–222, just before the engage manoeuvre.
  Missing the handle does not end the episode, so robolab's failure-weighted sampling never favoured the pickup.
  The test script overrides start sampling per instance, so tests are unaffected.
- **Finer engage reward** `hook_to_ref_engage_fine`: std 2 cm, weight 4, frames lift−30 … lift+5.
- `vm_eval_final.sh` runs the same test matrix afterwards and shuts the VM down. The v7b results on the VM were
  moved to `~/eval_final_v7b/`.

## Paper-bag profile (prepared 2026-11-18; training starts when the user says)

The user asked for the next training to use the Whole Foods paper bag they measured: 35 cm tall × 30 cm wide,
handle 9 cm wide × 9 cm high. Bag geometry is now a named profile (`sim/step4_bag/bag_profiles.py`, selected with
`HCR_BAG`). `sim12` = the old bag (default, v1–v8). `wf` = the paper bag:
- Box 30 × **17** × 35 cm. The depth was not measured; 17 cm is assumed (standard grocery bag).
- Handle posts at ±4.5 cm, radius 4 mm. Bar centre 43.6 cm above the floor (old: 36.2 cm). Modelled rigid.
- Files: `assets/bag_wf.urdf`, `bag_placement_wf.json`, `motion/step2_gmr/results/IMG_0531_hook_wf/`
  (`bag_pickup_IMG_0531_hook_wf.npz` for robolab; FK check 1 mm).

Hook-edited reference for `wf` (`HCR_BAG=wf hook_edit.py`), with three profile settings:
- `pick_push` 5 cm: the pickup handle is 5 cm further out along the forearm. Without it, the taller and deeper box
  overlapped the right thigh by up to 2.6 cm during the squat.
- `drop_reach` 0.37 m (old 0.33): same reason at the set-down.
- `carry_out` 3.5 cm: from the lift to the set-down, the hook is shifted sideways (base +y). The 35 cm bag hangs
  low between the legs. Without the shift it overlapped the right thigh by up to 1.9 cm in 17 of 76 sampled carry
  frames. With 5 cm it hits the left thigh (1.5 cm), so 3.5 cm is the compromise. What's left: ≤ 7 mm while the
  bag is still on the floor (frames 312–327) and ≤ 3 mm mid-carry. The pickup crossfade back to the reference is
  dropped when the carry shift is on; it caused an 8 rad/s jump.
- Checks: waypoint error < 0.2 mm; max joint speed 6.05 rad/s, the same as the original clip; inside soft limits.
  Hook-to-bag clearance: pickup ≥ 2.2 mm (old 7 mm), release ≥ 8 mm.
- The `sim12` output is unchanged (byte-identical motion).

Expected difficulty: the 9 cm handle leaves the hook ±1.9 cm sideways (old ±3.4 cm), so expect a lower pickup
rate than `sim12`. Launch: upload the files listed in `vm_start_wf.sh`, then
`RESUME=<v8 checkpoint> ITERS=3000 bash ~/vm_start_wf.sh`.

### v8 result (`model_25899`, 20:03–21:24 UTC, no NaN crash; matrix 21:24–21:41; VM stopped 21:46)

Totals over 5 masses (0.5–2 kg), 64 envs each = 320 per row; v7b @ 23400 in brackets:

| Test | Success | Lifted ≥ 10 cm | No fall |
|---|---|---|---|
| Full task, clean | 47/320 (56) | **100** (72) | 319 |
| Full task, randomized | **64/320** (53) | **126** (69) | 310 |
| From the lift, clean | 199/320 (250) | – | 320 |
| From the lift, randomized | 196/320 (210) | – | 319 |

- Pickup clearly improved: 40–80% more bags lifted.
- Carry/set-down regressed, mostly at heavier bags (from the lift, clean 2 kg: 27/64, v7b 46/64), because 35% of
  episodes now practise only the pickup. Net full-task success: better randomized, slightly worse clean.
- Next run: lower `PICK_FOCUS` (≈ 0.15) to rebalance. Checkpoint `~/hcr_ckpt/step4_v8_25899.pt`;
  results `results/v8_final/`.

## Localization-error test (2026-11-19)

Question: how much of the pickup failure comes from the robot not knowing exactly where it is (odometry error on
the target observation) vs. the policy's own imprecision? `vm_drift_test.sh`: v8 `model_25899`, from frame 0,
clean, 1 kg, 128 envs. Only the per-episode odometry error (`HCR_ODO_DRIFT`, uniform ±d in x and y) is changed;
training used ±3 cm.

| Odometry error | Success | Lifted ≥ 10 cm | No fall |
|---|---|---|---|
| 0 (perfect localization) | **41/128 (32%)** | 60/128 (47%) | 128/128 |
| ±3 cm (training value) | 22/128 (17%) | 36/128 (28%) | 128/128 |
| ±6 cm | 20/128 (16%) | 31/128 (24%) | 128/128 |

- Localization error roughly halves success (32% → 17%).
- With perfect localization the hook still misses about half the time (47% lifted), so the other half of the
  problem is policy precision. Both need work: less drift (shorter approach, wider handle) and a more precise
  pickup (training).
- ±3 → ±6 cm costs little more: most of the runs that rely on accuracy already fail at ±3 cm.

**GPU change.** On 2026-11-19 Google set the project's L4 quota to 0 in every region. A request was refused for
"not enough usage history". "GPUs (all regions)" is still 1, and per-region V100 quota is 1. P100 is no longer
offered in any zone. New VM `hcr-v100` (n1-standard-8 + V100 16 GB, spot, ~$1.70/h) in us-central1-b boots
from the same disk `hcr-gpu`, which was detached from the stopped `hcr-gpu` VM (still exists, no disk).
Changes on the disk:
- Kernel module switched to NVIDIA's proprietary `linux-modules-nvidia-580-server` (the open module needs Turing+).
- torch 2.11.0+cu128 → **2.11.0+cu126**, torchvision 0.26.0+cu126 (the cu128 build has no sm_70 kernels).
  Both also work on an L4.
To go back to the L4: stop `hcr-v100`, detach the disk, attach it to `hcr-gpu` as boot disk.

## v9: miss detection + retry on the Whole Foods bag (2026-11-19, branch `step4-retry`)

User decisions (2026-11-19): add miss detection and retry, **up to 5 retries**; **no step before the pickup is
confirmed** (kicking the bag is bad); the **two largest rewards are picking the bag up and not falling**; train on
the **Whole Foods bag** (`HCR_BAG=wf`: 30 × 17 × 35 cm, 9 × 9 cm handle; the user confirmed the real handle is
rigid and stays upright). Training on a separate branch; main was pushed first. Walk-in distance unchanged (the
user may shorten it later).

Why: v8 only replays the clip. If the hook misses, it never notices; it stands up, walks to the drop spot with an
empty hook and "sets down" nothing. And its pickup aim reward pointed at the reference path, not at where the robot is
told the handle is.

**Reference clock with a gate** (`BagMotionCommand._update_command`):
- `CHECK` = first frame after the lift where the reference hook is 4 cm above its lift height (wf: **335**). The
  feet are planted from ≈ 175 to ≈ 400 in the reference (checked: foot speed ≤ 0.04 m/s, one 5 mm shuffle at 340),
  so the whole retry loop happens without a step.
- At `CHECK` the bag must be ≥ 2 cm up, upright, with the handle within 5 cm of the hook throat. Yes → continue
  (carry, walk, set-down). No → the clip plays **backwards** to `RETRY_FRAME` = 232 (squatting, hook behind the bag;
  reference velocities flip sign, so the motion stays smooth), the aim moves to the next search point, and the
  pickup plays again. ≈ 4.1 s per retry.
- After the 5th retry misses, the clip plays back to frame 180 (standing, feet planted) and **holds** there: the
  robot stands still. The episode ends 3 s later.
- Search pattern (along the bar, across the bar): 0, +2, −2, +4, −4 cm along the bar, then 2 cm deeper. The 9 cm
  handle catches ≈ ±1.9 cm along the bar.
- On hardware, "bag on the hook" comes from the right-arm load (joint torques ≈ 1 kg more), not from the bag state.
  Calibrating that threshold is a step-5 task.

**Rewards** (changes vs v8):

| Term | v9 | Note |
|---|---|---|
| `pickup_bonus` | 60 × 25 steps (= 30 per pickup) | × (1 − 0.1 × retry number) |
| `fall` (new) | −1500 one step (= −30) | anchor height / orientation / 3-D position terminations |
| `retry_cost` (new) | −4 per s | while retrying or after giving up; offsets the tracking reward, so missing on purpose never pays |
| `bag_disturbed` (new) | −2 | bag sliding (speed, distance from its spawn point) while not on the hook |
| `bag_lifted` | 2 → 4 | |
| `hook_to_cmd` (new, replaces `hook_to_ref_engage*` in the pickup) | 6 / 3 (coarse) / 4 (fine) | reference hook path **shifted to the commanded handle** (known placement + odometry error + search offset): "put the hook exactly where you are told the handle is". The search only works if the policy follows the command |
| `hook_to_ref` | release window only | |

**Other changes:** bag placement error ±2 cm, ±5° (hand placement on a tape mark; odometry error stays ±3 cm); the
target observation switches to the set-down spot when the pickup is confirmed (was: at the lift frame);
`bag_dropped` only after confirmation; episodes 18.2 s → 53 s; two time-out terminations end the episode 0.5 s
after the clip end or 3 s after giving up; half of the pickup-focus resets start at a random later attempt
(practice for retries and giving up). Observation size unchanged, so v8 loads directly.

**Eval** (`eval_bagcarry.py`): runs in real time until every env has finished the clip, given up or fallen; new
results: pickups confirmed, gave up, attempts used by the successes, bag pushed > 5 cm before the pickup.

**Smoke test** (V100, v8 `model_25899` on the wf bag, 32 envs, clean): env 0 checked at 335, rewound to 232 five
times, then rewound to 180 and held; 32/32 no fall, 27/32 gave up (v8 never trained on this bag). 3-iteration
training test: all reward terms active, 2.3 s/iteration.

**Run:** started 2026-11-19 23:17 UTC on `hcr-v100`, from v8 `model_25899`, 6000 iterations (≈ 3.8 h), then
the usual test matrix (`vm_eval_final.sh`, `HCR_BAG=wf`), then the VM shuts down.

**v9 bug found at iteration ≈ 27 500 (2026-11-20 00:10 UTC).** 61% of episodes ended as `bag_dropped`, 33% gave up,
**none** reached the end of the clip, and robolab's failure-weighted sampler put 58% of starts in one bin (≈ frame
622, the set-down). Cause: `bag_dropped` used a fixed window up to `place_min − 25` = 647, but the taller wf bag
reaches the floor about 25 frames earlier (reference bag bottom 5 cm at 630, 0.5 cm at 650), so correct set-downs
were terminated as drops. Same class of problem at the lift: between the lift and ≈ 340 the reference hook is too
low to hang the wf bag on it, so resets there spawned the bag in the floor.
Fix (v9b): "dropped" = bag on the floor while the reference still holds it ≥ 10 cm up (reference bag height per
frame, computed from the motion); no episode starts between the lift and `HANG_FROM` (first frame after `CHECK`
with the reference bag ≥ 6 cm up; those starts become pickup practice); the bag hangs at reset only where the
reference holds it clear of the floor; the pickup check fires at `t ≥ CHECK` (was `==`). Carry eval starts at
`HANG_FROM`.
Two more problems found while testing v9b (both fixed before the final launch):
- robolab's RPO config restarts the motion inside the same episode at the clip end (teleporting the robot), so
  `motion_done` never fired and the eval never saw an env finish. Now the clock HOLDS the last frame
  (`clip_done`), `motion_done` ends the episode 0.5 s later, and the eval stops each env there.
- After the release the empty hook rises, so "reference bag ≥ 10 cm up" was true again and correct set-downs
  ended as drops (first relaunch: 69% of starts in the release bin). The drop check now stops at `place_min`.
Smoke tests with v8 on the wf bag: from `HANG_FROM` (bag on the hook) 10/32 success, 32/32 finish the clip, 0 falls;
from standing 4/32 pickups confirmed, 26/32 gave up after 5 retries, 2/32 falls.
**v9b run:** started 2026-11-20 00:35 UTC from v8 `model_25899`, 6000 iterations (2.0 s/it ≈ 3.4 h), then the test
matrix. First 80 iterations: 66% of episodes finish the clip, 10% drops, 20% give up. The first v9 run (stopped at
≈ 27 500, ≈ 1 h) is not used.

### v9b result (`model_31898`, 00:35–04:02 UTC; matrix 04:02–04:26; VM auto-shutdown 04:41)

Whole Foods bag, 64 envs per test, totals over 5 masses (0.5–2 kg) = 320 per row. "Pickup confirmed" = the hook check
passed (on any attempt). Training end: 65% of episodes finish the clip, 21% bag dropped, 12% gave up, 1.5% falls.

| Test | Success | Pickup confirmed | Lifted ≥ 10 cm | Still hooked mid-carry | No fall | Gave up |
|---|---|---|---|---|---|---|
| Full task, clean | 31/320 (10%) | 200/320 | 128 | 32 | 263/320 | 105 |
| Full task, randomized | 18/320 (6%) | 150/320 | 105 | 28 | 246/320 | 159 |
| From `HANG_FROM` (bag on the hook), clean | 72/320 (23%) | 320 | 314 | 118 | 319/320 | 0 |
| From `HANG_FROM`, randomized | 73/320 (23%) | 320 | 306 | 112 | 319/320 | 0 |

Findings:
- **The carry/set-down is now the bottleneck** (23% success even from a guaranteed hook). "Still hooked mid-carry"
  (bar < 3 cm from the hook throat) undercounts: the failure video below shows the bar riding ≈ 4.5 cm out on the
  hook for the whole walk (bag carried fine), then at the set-down the hook does NOT come free: the rising arm
  lifts the bag again to 46 cm and flings it ≈ 1 m away. How many carry failures are this vs. a real slip is not
  measured yet. `bag_dropped` (training, before the set-down only) rose from 10% to 21%.
- **Retries barely help:** of 49 full-task successes, 41 were first-attempt; retries add ≈ 8. 33–50% of episodes
  still give up after 5 retries. The retry pickup is a confirmed hook only 45–60% of the time overall.
- **Falls from standing: ≈ 18–23%**, vs ≈ 0–3% in v8. They happen only in full-task episodes (long, with
  rewinds), not from `HANG_FROM`.
- Bag pushed > 5 cm before the pickup: 36/320 clean, 51/320 randomized.
- Not comparable 1:1 with v8 (different bag), but the full-task success rate (10% clean) is no better than v8 on
  the stand-in bag (15%).

Files: `sim/step4_bag/results/v9b_final/` (JSONs, trajectories, `full_task_clean_1kg.mp4`,
`full_task_clean_1kg_carry.mp4`), checkpoint `~/hcr_ckpt/step4_v9b_31898.pt`, logs `~/HCR/results_v9b/`.
`render_rollout.py` now follows the trajectory's `frame` (the reference clock rewinds on retries).

Failure videos (`HCR_SAVE=slip|gaveup|fell` in `eval_bagcarry.py`, `vm_eval_failures.sh`, 1 kg clean):
`failure_clean_1kg_carry_slip.mp4` (no unhook at the set-down, bag re-lifted and thrown), `failure_clean_1kg_gaveup.mp4`
(5 missed retries, bag lifted ≤ 6 cm), `failure_clean_1kg_fell.mp4` (fall during a retry pickup).

## v10: trapezium handle (2026-12-01)

User's design: the same Whole Foods box with a rigid **trapezium handle**: posts from the box's top corners
(30 cm apart) leaning in to a 10 cm top bar 20 cm above the box (bar at 55 cm, 1.6 cm thick). Profile
`HCR_BAG=wft`. Why: the wide lower opening tolerates sideways error, lifting slides the bar to the centre of the
hook, and the taller opening gives room to slide in and back out (v9b's main failures: missed pickups, and the hook
not coming free at the set-down).

Motion re-fit (`hook_edit.py`, `HCR_BAG=wft`): IK p95 0.3 mm, within the soft limits, no faster than the original.
Closest hook-to-bar approach 1 cm. New: `carry_floor` (bag ≥ 6 cm up from the lift to the set-down). The reference
hand keeps dropping for ≈ 70 frames after the lift (the human is still squatting), which with the 11 cm taller handle
would have pushed the bag 14 cm into the floor. Carry: bag bottom ≈ 25 cm up, ≈ 10 cm from the legs. `SEAT`/`UNDER`
now follow the bar radius. The legs are unchanged, so the robot still squats as deep as in the video.

Training changes: `bag_relifted` (−20, bag above 3 cm after release + 10 frames), `bag_placed` 1 → 4,
`HCR_MAX_RETRIES=2`, eval "hooked mid-carry" 3 → 5 cm (= the pickup check), failure trajectories saved at the end of
the eval matrix. Handle-size randomization is not done (needs per-env bag assets).

Smoke test, v9b `model_31898` unchanged on wft (32 envs, 1 kg): from standing 11/32 no fall (same code on wf:
25/32); from `HANG_FROM` (294) the bag comes off at once (the arm follows the old reference, not the new
carry-floor arm path). Both expected before fine-tuning.
**v10 run:** started 2026-12-01 20:05 UTC from v9b `model_31898`, 6000 iterations, then the test matrix + failure
videos; VM auto-shutdown.

### v10 result (`model_37897`, 20:05–23:25 UTC; matrix to ≈ 23:45)

320 trials per row (5 masses × 64). v9b (old 9 cm handle) in brackets.

| Test | Success | Pickup confirmed | Hooked mid-carry (5 cm) | Placed upright in square | No "fall" |
|---|---|---|---|---|---|
| Full task, clean | 5/320 (31) | 75 (200) | 18 | 9 | 41 (263) |
| Full task, randomized | 1/320 (18) | 94 (150) | 8 | 7 | 54 (246) |
| From `HANG_FROM`, clean | **66/320 (72)** | 320 | **265** | 70 | 289 (319) |
| From `HANG_FROM`, randomized | **71/320 (73)** | 320 | **266** | 77 | 302 (319) |

- The carry works much better on the trapezium handle: 83% still hooked mid-carry (v9b, 3 cm metric: 37%). Remaining
  carry failures: real slips mid-walk (`v10_clean_1kg_carry_slip.mp4`, frame ≈ 430) and set-downs off the spot
  (1 kg: 63/64 lifted, 55/64 hooked mid-carry, set-down median **0.44 m** from the spot, 16/64 inside ±20 cm).
- Full task collapsed: **87% "falls" at 2.2–2.6 s**, with the robot upright. These are anchor terminations. From
  frame 0 the reference stands still until ≈ frame 80 and then walks −x; the robot creeps +x and then walks the
  wrong way (0.8 m off the path at 2.4 s). v9b on wft (before any training) already did this (21/32); training did
  not fix it because robolab's failure-weighted sampler starts episodes where failures happen (≈ frame 115), from
  where the robot recovers, and almost never at frame 0. Cause of the initial creep: most likely the new target
  observation (handle 11 cm higher) at the start pose.
- The hang-spawn bug (bar 2 mm inside the hook) affected v10 *training* only; the eval used the fixed spawn.

### v10b (launched 2026-12-01 23:50 UTC)

From v10 `model_37897`, 6000 iterations, with the hang-spawn fix and `ZERO_FOCUS = 0.2` (20% of resets start at
frame 0, the real start). Same rewards. Then the test matrix + failure videos; VM auto-shutdown.

### v10b result (`model_43896`, 23:50–03:20 UTC; matrix done 03:42, VM stopped)

320 trials per row (5 masses × 64). v10 in brackets.

| Test | Success | No "fall" | Pickup confirmed | Hooked mid-carry (5 cm) | Gave up | Bag pushed before pickup |
|---|---|---|---|---|---|---|
| Full task, clean | **65/320 (5)** | **305 (41)** | 279 (75) | 126 | 28 | 18 |
| Full task, randomized | **49/320 (1)** | **273 (54)** | 247 (94) | 149 | 30 | 29 |
| From `HANG_FROM`, clean | **106/320 (66)** | 317 (289) | 320 | 223 (265) | 0 | 0 |
| From `HANG_FROM`, randomized | **84/320 (71)** | 300 (302) | 320 | 225 (266) | 0 | 0 |

- `ZERO_FOCUS` fixed the walk-in drift: 95% of full-task runs stay up (v10: 13%), 87% confirm the pickup.
  Best full task so far (v9b: 31/320 clean).
- Carry (from `HANG_FROM`) up to 33% clean. Success by mass (clean, full / carry): 0.5 kg 11/13, 1 kg 10/26,
  1.25 kg 19/18, 1.5 kg 13/24, 2 kg 12/25 (of 64).
- Main loss now **after** the pickup: only ~45% of full-task runs are still hooked mid-carry, and set-downs land a
  median 0.27–0.43 m from the spot (success needs inside the square). Training `bag_dropped` stayed ≈ 0.5.
- Videos (`results/v10b_final/`): `v10b_clean_1kg.mp4` (success), `v10b_slip.mp4`, `v10b_fell.mp4`,
  `v10b_gaveup.mp4`. Checkpoint kept locally at `~/hcr_ckpt/step4_v10b_43896.pt`.
- Cost ≈ $9 (training + matrix) + $0.15 (fetch).

### Re-check of v10b against the videos (2026-12-02)

The user: "this model sucks". The frames agree. The v10b 1 kg "success" swings the bag (tilt up to 31°, bag at 1.3 m/s
while walking at ~0.3 m/s) and FLINGS it at the release (2.3 m/s). It counts only because it landed upright in the
square. Joint limits were never measured. Checked on the saved v10b runs against `robot/urdf/rpo_hook.urdf`:
left ankle pitch past its HARD limit for 46–86 steps per run (deep squat), hip pitch at its limit, and arm joints
above their 8 rad/s speed limit (up to 57 rad/s in the "fall" run). The reference motion itself stays inside 90% of
every position limit and every speed limit, so the policy causes these.

## v11: fresh policy, safety first, calm bag (launched 2026-12-02 19:00 UTC)

User priorities (2026-12-02): (1) never fall, obey all joint limits, close to 100% of the time; (2) then pick up,
carry and set the bag down GENTLY; slower motion is fine; minimise bag motion. Trained FROM SCRATCH (no checkpoint)
so none of v10b's habits carry over.

- **Slower reference:** `HCR_BAG=wfts` = wft bag, reference 1.5× slower (`motion/step2_gmr/slow_motion.py`):
  18.2 s → 27.3 s, peak joint speed 6.0 → 3.9 rad/s. All frame constants in the task scale with it (`bagcarry.fr`).
- **Safety terms:** real-fall termination (base below 0.28 m or tilted > 45°; reference: 0.41–0.78 m, ≤ 12°),
  fall penalty −30 → −50 per fall (now above the pickup bonus), soft (90%) position-limit penalty −10 → −100,
  new HARD position-limit penalty (−2000 × rad over), joint-speed penalty above 90% of the actuator limit.
- **Calm-bag terms** (while the bag is on the hook): swing rate (roll/pitch angular velocity²), tilt, bag
  velocity relative to the forearm; at the set-down: landing speed above 0.15 m/s, any bag motion after the release.
- **Eval:** new `safe` (no fall of any kind, no hard-limit excess > 0.005 rad, no joint above its speed limit) and
  `gentle_success` (success AND safe AND bag tilt ≤ 20° while carried, landing ≤ 0.5 m/s, bag ≤ 0.2 m/s after the
  release), plus percentiles of each. The old `success` is kept for comparison.
- Run: 20000 iterations (≈ 2.1 s each, ≈ 11.7 h), then the test matrix, then VM auto-shutdown. Expected done
  ≈ 07:45 UTC 2026-12-03. Cost ≈ $22.

### v11 check at iteration 4800, and the v11b fix (2026-12-02 22:01 UTC)

1 kg, clean, 64 runs: whole task **64/64 no real fall**, 59/64 no hard joint-limit hit, 50/64 no speed-limit
excess, pickup confirmed 38/64, but **0/64 still hooked mid-carry** and 0/64 success. From the hang start: bag tilts
to ~88° and slides off within 1–2 s. Training: real falls 3.7% → 0.7% of episode endings, but bag drops rose
steadily to 74%. Cause (my design error): the calm-bag penalties apply only while the bag is on the hook, and a drop
had no penalty, so dropping the bag was the cheapest way to stop them.

v11b (resumed from v11 `model_5000`, 15000 more iterations to the planned 20000):
- `bag_drop_penalty`: −50 once when the episode ends with a dropped bag (same as a fall).
- `HANG_FOCUS = 0.15`: 15% of resets start just after the lift with the bag on the hook (carry practice).
Expected done ≈ 07:15 UTC 2026-12-03, test matrix ≈ 08:15 UTC. Total v11 + v11b cost ≈ $23.

### v11b result (`model_13000`; training crashed at iteration 13011, tests 03:02–03:32 UTC 2026-12-03)

Training stopped at 13011/20000. One step's reward exploded (mean reward −1.3e31, a finite but huge value that the
NaN guard does not catch), PPO's action std went negative and rsl_rl raised "normal expects all elements of
std >= 0.0". The test matrix ran on `model_13000`. Mean reward had been flat at −50 to −60 since ~iteration 7000.

320 trials per row (5 masses × 64):

| Test | Success | No real fall | No hard joint-limit hit | Safe* | Pickup confirmed | Gave up | Hooked mid-carry |
|---|---|---|---|---|---|---|---|
| Full task, clean | **0** | **320** | 310 | 97 | 60 | 161 | 4 |
| Full task, randomized | **0** | **320** | 292 | 93 | 98 | 174 | 4 |
| From `HANG_FROM`, clean | **0** | 320 | 319 | 1 | 320 | 0 | 202 |
| From `HANG_FROM`, randomized | **0** | 318 | 301 | 36 | 320 | 0 | 130 |

*Safe = no termination of any kind (also deviation from the reference), no hard-limit hit, no joint over its speed limit.

- Safety goal partly met: **no real falls** (640/640 full-task runs) and hard joint limits respected in 94%.
  Speed limits are still exceeded in 28–48% of runs, and half the runs end on reference-deviation terminations.
- Task goal failed: the policy learned to **give up** (about half the full-task runs stand still after the
  missed pickups). With the drop penalty, carry penalties and joint penalties, standing still was the safest
  return. When the bag does start on the hook, it stays on mid-carry in 63% of runs (clean), but it swings
  (median tilt 27–35°), lands at 0.5–0.65 m/s, and the robot does not reach the set-down spot (bag 1.5 m away).
- Conclusion: learning everything at once from scratch with heavy penalties did not work in 13000 iterations.
- Cost: v11 + v11b ≈ $15 (VM 19:00–03:47 UTC) + $0.30 fetch.
- Videos (`results/v11b_final/`, 1 kg, clean, `model_13000`): `v11b_full_task_clean_1kg.mp4`, `v11b_carry_clean_1kg.mp4`
  (starts with the bag on the hook), `v11b_gaveup.mp4`, `v11b_fell.mp4`. No slip example: no run kept the bag long enough.

## v12: two stages (2026-12-03). Stage 1 = robot only, safety; stage 2 = add the bag

After v11 (everything at once, from scratch: no falls but the policy gave up on the bag), training is split in the
user's priority order. Stage 1 = new task `RPO-SafeMimic` (`sim/step4_bag/safemimic/`): step 3's motion tracking (no
bag) on the slow hook-edited reference (`wfts`), with the v11 safety terms (real-fall termination, fall −50, hard and
soft joint-position limits, joint speed above 90% of the actuator limit). Resumed from the step 3 checkpoint
(`model_14999`). New safety test `eval_safe.py` (whole clip from frame 0; also reports WHICH joints violate and the
share of steps at the torque limit). v11c fix (shared code): each step's total reward is clamped to ±100 and the
hard-limit excess is capped at 0.5 rad per joint, so v11b's crash (one huge finite reward) cannot recur.

### Safety test of the step 3 policy (256 runs each, `results/v12_stage1/safe_step3_*.json`)

| Motion | Mode | Safe | No real fall | No deviation stop | No hard-limit hit | No speed-limit excess |
|---|---|---|---|---|---|---|
| step 3's own (1×, not hook-edited) | clean | **242/256** | 256 | 256 | 256 | 242 (ankle pitch, ≤ 1.9 rad/s over) |
| step 3's own | randomized (pushes) | 108/256 | 256 | 223 | 233 | 130 (ankles) |
| new slow `wfts` | clean | 0/256 | 51 | 0 | 4 | 3 |
| new slow `wfts` | randomized | 0/256 | 84 | 0 | 13 | 12 |

Step 3 was nearly safe on its own clip (95% clean; only ankle speed). On the slow hook-edited clip it falls in 80%:
the policy has never seen it. Stage 1 run: 5000 iterations from `model_14999` (1.35 s each, ≈ 1.9 h), launched
15:11 UTC 2026-12-03, then the safety test; VM auto-shutdown. Expected ≈ 17:20 UTC, ≈ $5.

### Stage 1 result (`model_19998`, test 17:10 UTC; drift check 21:55 UTC 2026-12-03)

| Policy | Motion | Mode | Safe | No real fall | No deviation stop | No hard-limit hit | No speed-limit excess |
|---|---|---|---|---|---|---|---|
| step 3 | slow `wfts` | clean | 0/256 | 51 | 0 | 4 | 3 |
| **stage 1** | slow `wfts` | clean | 57/256 | **256** | 65 | **256** | 243 (ankle pitch, ≤ 2.5 rad/s over) |
| **stage 1** | slow `wfts` | randomized | 50/256 | **256** | 58 | 255 (one ankle at 0.005 rad) | 235 (ankle pitch, ≤ 4.5 rad/s over) |

- Falls and joint limits: solved. 0 real falls in 512 runs, no hard joint-limit hits (one 0.005 rad touch),
  torque at its limit 0.4% (clean) / 1.9% (randomized) of steps. Only remaining limit issue: ankle pitch speed
  (5–8% of runs).
- What still fails: every non-safe run is the 0.8 m path-deviation stop (`anchor_pos_3d`), not a fall.
  Drift check (`safe_drift_clean.json`, 128 runs, new fields `termination_frame_hist` and
  `mean_xy_drift_m_alive_by_frame`): the robot barely walks during the slowed walk-in. At frame 300 the reference
  has walked 0.75 m and the robot is 0.66 m behind. 49 of 102 stops are at frames 200–299 (end of the walk-in), most
  of the rest at 600–899 (carry walk) with the walk-in lag still carried. Likely cause: the 1.5× time-stretch keeps
  the same stride but slows the cadence (long slow steps), and with heavy fall and speed penalties, shuffling in
  place is the safest return.
- Cost: ≈ $3.50 (training + test) + $0.30 (restart for fetch and drift check). Checkpoint: `~/hcr_ckpt/step4_v12_stage1_19998.pt`.

### Stage 1 videos and the "no 0.8 m stop" test (22:20 UTC 2026-12-03)

`eval_safe.py` gained `--record` (saves example runs: best, stopped on the walk-in, stopped on the carry, worst
ankle speed) and `--no_dev_stop` (keeps only the real-fall termination, to see where the drift goes). New renderer
`sim/step4_bag/render_safe.py`: one panel, solid robot = policy, see-through blue robot = reference, a line between
the torsos (green → red towards 0.8 m), phase and status at the top, speed-limit warnings, and a graph of the gap over
the whole clip at the bottom.

- **Without the 0.8 m stop** (128 clean runs, `safe_clean_nostop.json`): 123/128 finish the whole clip with no fall,
  no hard-limit hit and no speed excess (5 ankle-speed excesses), 0 falls. The robot is safe but walks its own path,
  ≈ 0.75–0.85 m from the reference on average (worst 1.4 m), almost all of it picked up during the walk-in.
- Videos (`results/v12_stage1/videos/`): `stage1_overview.mp4` (intro + 6 examples, ≈ 3 min) and single clips
  `stage1_clean_best`, `stage1_clean_stop_walkin`, `stage1_clean_stop_carry`, `stage1_clean_ankle_speed`,
  `stage1_clean_nostop_median`, `stage1_clean_nostop_worst`, `stage1_rand_best`, `stage1_rand_stop_walkin`.
- Cost: VM ≈ 10 min, ≈ $0.30.
- Side-by-side clips for slides (same style as earlier policies, `render_rollout.py`: reference left, policy right,
  same camera): `v12s1_clean_best`, `v12s1_drift_walkin` (stopped at 0.8 m, 5.6 s), `v12s1_drift_carry`,
  `v12s1_full_clip_no_stop` (typical run with the 0.8 m stop off), `v12s1_pushes_best` (random pushes + noise).
