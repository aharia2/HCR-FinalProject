"""Render stage-1 (RPO-SafeMimic) example runs so failures are easy to see (step 4 v12, 2026-12-03).

    HCR_BAG=wfts MUJOCO_GL=egl ~/HCR/third_party/.venv-gmr/bin/python sim/step4_bag/render_safe.py \
        traj_a.npz "Title A" traj_b.npz "Title B" ... --out reel.mp4 [--each <dir>]

Input: traj_<tag>_<kind>.npz from `eval_safe.py --record`. One panel per run:
  * solid robot = the policy; see-through blue robot = the reference it should follow (same scene)
  * a line between their torsos, green -> red as the gap grows towards the 0.8 m stop
  * top: time, phase of the task, status; red warning when a joint is above its speed limit
  * bottom: the torso gap over the whole run, with the 0.8 m stop line
Stopped runs end on a held frame saying why. With several runs, each gets a title card and they are joined.
"""
import argparse
import json
import pathlib
import sys

import cv2
import mujoco
import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "motion" / "step2_gmr")); sys.path.insert(0, str(REPO / "sim" / "step4_bag"))
from analyze_retarget import load_model  # noqa: E402
import bag_profiles  # noqa: E402

BAG = bag_profiles.get()
P = json.load(open(REPO / f"sim/step4_bag/bag_placement{BAG['suffix']}.json"))
PK, RL = P["hook_edit"]["PICK"], P["hook_edit"]["REL"]
PHASES = [(0, "walk to the bag"), (PK["start"], "reach down + hook the bag"), (PK["rejoin"], "carry (walk)"),
          (RL["start"], "set the bag down + unhook"), (RL["rejoin"], "step back + stand")]
STOP = 0.8
W, H, GH = 960, 540, 110          # frame, graph strip height
FPS, SKIP = 25, 2                 # 50 Hz sim -> 25 fps video, real time


def phase(k):
    return [n for f, n in PHASES if k >= f][-1]


def draw_graph(img, gap, n_now, T):
    y0 = H - GH; cv2.rectangle(img, (0, y0), (W, H), (245, 245, 245), -1)
    x = lambda i: int(40 + (W - 60) * i / max(T - 1, 1))
    y = lambda g: int(H - 15 - (GH - 30) * min(g, 1.2) / 1.2)
    short = ["walk in", "hook + lift", "carry", "set down", "step back"]
    for r, (f, n) in enumerate(PHASES):
        if f < T:
            if r:
                cv2.line(img, (x(f), y0 + 5), (x(f), H - 15), (200, 200, 200), 1)
            cv2.putText(img, short[r], (x(f) + 4, H - 3), 0, 0.36, (120, 120, 120), 1)
    cv2.line(img, (40, y(STOP)), (W - 20, y(STOP)), (0, 0, 220), 1)
    cv2.putText(img, "0.8 m stop", (W - 110, y(STOP) - 4), 0, 0.4, (0, 0, 220), 1)
    cv2.putText(img, "gap to reference (m)", (45, y0 + 14), 0, 0.42, (60, 60, 60), 1)
    for v in (0.0, 0.4, 0.8):
        cv2.putText(img, f"{v:.1f}", (5, y(v) + 4), 0, 0.35, (90, 90, 90), 1)
    pts = np.array([(x(i), y(gap[i])) for i in range(0, n_now + 1)], np.int32)
    if len(pts) > 1:
        cv2.polylines(img, [pts], False, (40, 40, 40), 2)
    cv2.circle(img, (x(n_now), y(gap[n_now])), 4, (0, 0, 220), -1)


def render_run(path, title, rr, model, Qref, perm, off, writer):
    R = np.load(path, allow_pickle=True)
    n = len(R["t"]); end = str(R["end"])
    gap = np.linalg.norm(R["ref_anchor"][:, :2] - R["robot_anchor"][:, :2], axis=-1)
    names = [str(s) for s in R["joint_names"]]
    vo = R["vel_over"].astype(np.float32)
    T = n if end == "finished" else int(P["frames"]["total"])   # graph x-axis = whole clip, so stops show where they hit
    d_ref, d_pol = mujoco.MjData(model), mujoco.MjData(model)
    walk = Qref[-1, :2] - Qref[0, :2]
    az = float(np.degrees(np.arctan2(walk[1], walk[0]))) + 90
    warn_until, warn_txt = -1, ""
    opt, pert = mujoco.MjvOption(), mujoco.MjvPerturb()
    frame = None
    for i in range(n):
        j = int(vo[i].argmax())
        if vo[i, j] > 0:
            warn_until, warn_txt = i + 25, f"SPEED LIMIT: {names[j].replace('_joint', '')} +{vo[i, j]:.1f} rad/s over"
        if i % SKIP:
            continue
        k = min(int(R["frame"][i]), len(Qref) - 1)
        d_ref.qpos[:] = Qref[k]; d_ref.qpos[:3] += off
        d_pol.qpos[:3] = R["root_pos"][i]; d_pol.qpos[3:7] = R["root_quat_wxyz"][i]
        d_pol.qpos[7:7 + len(perm)] = R["joint_pos"][i][perm]
        mujoco.mj_forward(model, d_ref); mujoco.mj_forward(model, d_pol)
        cam = mujoco.MjvCamera(); cam.distance, cam.elevation, cam.azimuth = 3.0, -12, az
        cam.lookat[:] = [(d_ref.qpos[0] + d_pol.qpos[0]) / 2, (d_ref.qpos[1] + d_pol.qpos[1]) / 2, 0.5]
        rr.update_scene(d_pol, cam)
        s = rr.scene; n0 = s.ngeom
        mujoco.mjv_addGeoms(model, d_ref, opt, pert, mujoco.mjtCatBit.mjCAT_DYNAMIC, s)
        for g in range(n0, s.ngeom):
            s.geoms[g].rgba[:] = (0.25, 0.5, 1.0, 0.35)
        if s.ngeom < s.maxgeom:                      # torso-to-torso gap line
            a, b = R["robot_anchor"][i].astype(np.float64), R["ref_anchor"][i].astype(np.float64)
            t = min(gap[i] / STOP, 1.0)
            g = s.geoms[s.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).flatten(),
                                np.array([t, 1 - t, 0.1, 1.0], np.float32))
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.012, a, b)
            s.ngeom += 1
        img = cv2.cvtColor(rr.render(), cv2.COLOR_RGB2BGR)
        cv2.rectangle(img, (0, 0), (W, 62), (255, 255, 255), -1)
        cv2.putText(img, title, (10, 22), 0, 0.62, (0, 0, 0), 2)
        cv2.putText(img, f"t = {k * 0.02:5.1f} s   phase: {phase(k)}", (10, 50), 0, 0.55, (40, 40, 40), 1)
        st, col = (("ON TRACK", (0, 140, 0)) if gap[i] < 0.4 else ("DRIFTING", (0, 140, 230)) if gap[i] < STOP
                   else ("OFF PATH", (0, 0, 220)))
        cv2.putText(img, f"{st}  gap {gap[i]:.2f} m", (W - 260, 50), 0, 0.6, col, 2)
        cv2.putText(img, "solid = policy   blue ghost = reference", (W - 330, 22), 0, 0.45, (120, 80, 0), 1)
        if i <= warn_until:
            cv2.putText(img, warn_txt, (10, 90), 0, 0.6, (0, 0, 220), 2)
        draw_graph(img, gap, i, T)
        writer.write(img); frame = img
    msg = ("FINISHED the whole clip: no fall, no joint-limit hit" if end == "finished" and vo.max() <= 0 else
           "FINISHED the clip (no fall) but a joint went over its speed limit" if end == "finished" else
           "STOPPED: torso 0.8 m off the reference path (NOT a fall)" if "anchor" in end else f"STOPPED: {end}")
    held = frame.copy()
    cv2.rectangle(held, (0, H // 2 - 40), (W, H // 2 + 20), (255, 255, 255), -1)
    cv2.putText(held, msg, (20, H // 2), 0, 0.75, (0, 0, 220) if "STOPPED" in msg else (0, 120, 0), 2)
    for _ in range(FPS * 3):
        writer.write(held)


def card(writer, lines):
    img = np.full((H, W, 3), 255, np.uint8)
    for r, (txt, sc, th) in enumerate(lines):
        cv2.putText(img, txt, (40, 150 + r * 50), 0, sc, (30, 30, 30), th)
    for _ in range(int(FPS * 3.5)):
        writer.write(img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("items", nargs="+", help="traj.npz title [traj.npz title ...]")
    ap.add_argument("--out", required=True)
    ap.add_argument("--intro", default="")
    a = ap.parse_args()
    runs = list(zip(a.items[0::2], a.items[1::2]))
    G = np.load(REPO / f"motion/step2_gmr/results/IMG_0531_hook{BAG['suffix']}/robot_motion_clean.npz", allow_pickle=True)
    Qref = G["qpos"]
    model = load_model()
    model.vis.global_.offwidth, model.vis.global_.offheight = W, H
    rr = mujoco.Renderer(model, H, W)
    rr._scene = mujoco.MjvScene(model, maxgeom=4000)
    R0 = np.load(runs[0][0], allow_pickle=True)
    mj_names = [str(s) for s in G["joint_names"]]; isaac = [str(s) for s in R0["joint_names"]]
    perm = [isaac.index(s) for s in mj_names]
    # align the GMR reference with the sim reference: torso_link at frame 0 vs the recorded reference anchor
    d = mujoco.MjData(model); d.qpos[:] = Qref[int(R0["frame"][0])]; mujoco.mj_forward(model, d)
    off = R0["ref_anchor"][0] - d.xpos[model.body("torso_link").id]
    chk = []
    for i in range(0, len(R0["t"]), 100):
        d.qpos[:] = Qref[min(int(R0["frame"][i]), len(Qref) - 1)]; d.qpos[:3] += off; mujoco.mj_forward(model, d)
        chk.append(np.linalg.norm(d.xpos[model.body("torso_link").id] - R0["ref_anchor"][i]))
    print(f"reference alignment offset {np.round(off, 3)}, residual max {max(chk):.3f} m")
    w = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    if a.intro:
        card(w, [(s, 0.8 if r == 0 else 0.6, 2 if r == 0 else 1) for r, s in enumerate(a.intro.split("|"))])
    for path, title in runs:
        if len(runs) > 1:
            card(w, [(title, 0.9, 2), (f"({pathlib.Path(path).stem})", 0.5, 1)])
        render_run(path, title, rr, model, Qref, perm, off, w)
    w.release()
    print("video:", a.out)


if __name__ == "__main__":
    main()
