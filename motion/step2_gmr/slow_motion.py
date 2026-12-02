"""Time-stretch a robolab reference motion and its bag placement file (step 4 v11, 2026-12-02).

User: "Feel free to make the motion slower if that helps. Right now it seems like the bag moves A LOT."
v10b measured the bag swinging up to 31 deg and 1.3 m/s while the robot walked at ~0.3 m/s. Slowing the whole
reference (walk-in, pickup, carry, set-down) lowers every acceleration the hook passes to the bag.

    HCR_BAG=wfts python motion/step2_gmr/slow_motion.py
reads the SOURCE profile's files (bag_profiles "slow_from", e.g. wft) and writes the new profile's files:
    motion/step2_gmr/results/IMG_0531_hook{suffix}/bag_pickup_IMG_0531_hook{suffix}.npz   (robolab format)
    sim/step4_bag/bag_placement{suffix}.json   (all frame numbers x slow, "slow": factor)

Positions are interpolated linearly, quaternions with normalised lerp (sign-aligned), velocities are interpolated
and divided by the factor (same path, slower).
"""
import json
import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "sim/step4_bag"))
import bag_profiles  # noqa: E402

BAG = bag_profiles.get()
S = float(BAG["slow"])
SRC = bag_profiles.get(BAG["slow_from"])


def resample(a, t):
    i0 = np.floor(t).astype(int).clip(0, len(a) - 1); i1 = (i0 + 1).clip(max=len(a) - 1)
    w = (t - i0).reshape(-1, *([1] * (a.ndim - 1)))
    return a[i0], a[i1], w


def main():
    src_npz = REPO / f"motion/step2_gmr/results/IMG_0531_hook{SRC['suffix']}/bag_pickup_IMG_0531_hook{SRC['suffix']}.npz"
    d = dict(np.load(src_npz))
    n = d["joint_pos"].shape[0]
    m = int(round((n - 1) * S)) + 1
    t = np.arange(m) / S
    out = dict(d)
    for k in ("joint_pos", "body_pos_w"):
        a, b, w = resample(d[k], t); out[k] = (a * (1 - w) + b * w).astype(np.float32)
    for k in ("joint_vel", "body_lin_vel_w", "body_ang_vel_w"):
        a, b, w = resample(d[k], t); out[k] = ((a * (1 - w) + b * w) / S).astype(np.float32)
    a, b, w = resample(d["body_quat_w"], t)
    b = np.where((a * b).sum(-1, keepdims=True) < 0, -b, b)
    q = a * (1 - w) + b * w
    out["body_quat_w"] = (q / np.linalg.norm(q, axis=-1, keepdims=True)).astype(np.float32)
    dst = REPO / f"motion/step2_gmr/results/IMG_0531_hook{BAG['suffix']}"
    dst.mkdir(parents=True, exist_ok=True)
    np.savez(dst / f"bag_pickup_IMG_0531_hook{BAG['suffix']}.npz", **out)

    # the GMR-format reference (used by the renderers for the side-by-side reference robot)
    g = dict(np.load(src_npz.parent / "robot_motion_clean.npz", allow_pickle=True))
    tg = np.arange(int(round((len(g["qpos"]) - 1) * S)) + 1) / S
    for k in ("qpos", "hook_pos", "human_rwrist", "human_rhand", "ground_shift"):
        a, b, w = resample(g[k], tg); g[k] = a * (1 - w) + b * w
    qq = g["qpos"][:, 3:7]; g["qpos"][:, 3:7] = qq / np.linalg.norm(qq, axis=-1, keepdims=True)
    np.savez(dst / "robot_motion_clean.npz", **g)

    P = json.load(open(REPO / f"sim/step4_bag/bag_placement{SRC['suffix']}.json"))
    fr = lambda v: int(round(v * S))
    P["frames"] = {k: (m if k == "total" else fr(v)) for k, v in P["frames"].items()}
    P["times_s"] = {k: round(v * S, 3) for k, v in P["times_s"].items()}
    for blk in ("PICK", "REL"):
        P["hook_edit"][blk] = {k: fr(v) for k, v in P["hook_edit"][blk].items()}
    P["slow"] = S
    P["geometry"]["profile"] = BAG["name"]
    P["note"] = P["note"] + f" | v11: {SRC['name']} reference slowed x{S} (motion/step2_gmr/slow_motion.py)"
    json.dump(P, open(REPO / f"sim/step4_bag/bag_placement{BAG['suffix']}.json", "w"), indent=2)
    # report: peak speeds before / after
    v0 = np.abs(d["joint_vel"]).max(0); v1 = np.abs(out["joint_vel"]).max(0)
    print(f"{n} -> {m} frames ({n / 50:.1f} s -> {m / 50:.1f} s); peak joint speed {v0.max():.2f} -> {v1.max():.2f} rad/s")
    print("frames:", P["frames"], "PICK:", P["hook_edit"]["PICK"], "REL:", P["hook_edit"]["REL"])


if __name__ == "__main__":
    main()
