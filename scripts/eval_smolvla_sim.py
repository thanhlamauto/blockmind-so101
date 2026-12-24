"""Closed-loop MuJoCo evaluation for a fine-tuned LeRobot SmolVLA policy.

Matches the exact units, timing (FPS=25 on 50 Hz MuJoCo ticks), cameras, and start-layout
distribution of `scripts/record_demos.py --fake --overhead`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from math import sqrt
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from so101_blocks.agent import LOOK, Agent
from so101_blocks.real.so101_robot import FakeFollower, RealRobot
from so101_blocks.scenes import random_spots
from so101_blocks.sim import HEIGHT, JOINTS, SimRobot

TASK_TEXT = "put the red cube on the blue cube"


def wilson(k: int, n: int) -> list[float]:
    p, z = k / n, 1.96
    c = p + z * z / (2 * n)
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    d = 1 + z * z / n
    return [round((c - h) / d, 4), round((c + h) / d, 4)]


def save_rollout_strip(frames: list[np.ndarray], out_path: Path, title: str, fps: int = 10):
    """Save a 4-frame horizontal rollout strip PNG without requiring GUI."""
    import cv2

    if not frames:
        return
    idxs = np.linspace(0, len(frames) - 1, min(4, len(frames)), dtype=int)
    tiles = []
    for i, idx in enumerate(idxs):
        img = frames[idx].copy()
        cv2.putText(img, f"t={idx/fps:.1f}s ({i+1}/4)", (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 3)
        cv2.putText(img, f"t={idx/fps:.1f}s ({i+1}/4)", (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (22, 32, 46), 1)
        tiles.append(img[:, :, ::-1])  # RGB -> BGR for cv2.imwrite
    strip = np.concatenate(tiles, axis=1)
    cv2.putText(strip, title, (16, strip.shape[0] - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 3)
    cv2.putText(strip, title, (16, strip.shape[0] - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (22, 32, 46), 1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), strip)


def make_obs_batch(sim: SimRobot, follower: FakeFollower, input_keys: list[str], task: str, device: str, img_h: int = 240, img_w: int = 320) -> dict:
    measured = follower.get_observation()
    state = np.array([measured[f"{j}.pos"] for j in JOINTS], dtype=np.float32)
    batch: dict = {
        "observation.state": torch.from_numpy(state).to(device),
        "task": task,
    }
    img_cache: dict[str, np.ndarray] = {}
    for k in input_keys:
        if not k.startswith("observation.images."):
            continue
        name = k.split("observation.images.", 1)[1]
        if name in ("wrist", "camera2"):
            src = "wrist"
        elif name in ("top", "overhead", "camera1"):
            src = "overhead"
        elif name.startswith("empty_camera") or (name.startswith("camera") and name not in ("camera1", "camera2")):
            # Empty placeholder camera slot (e.g. camera3 when empty_cameras=1)
            zeros = np.zeros((img_h, img_w, 3), dtype=np.uint8)
            batch[k] = torch.from_numpy(zeros).permute(2, 0, 1).float().div(255.0).to(device)
            continue
        else:
            src = name
        if src not in img_cache:
            img_cache[src] = sim.render(src, img_h, img_w)
        batch[k] = torch.from_numpy(img_cache[src]).permute(2, 0, 1).float().div(255.0).to(device)
    return batch


def load_policy_and_processors(checkpoint: str, device: str):
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    policy = SmolVLAPolicy.from_pretrained(checkpoint)
    policy.eval()
    policy.to(device)
    preprocessor, postprocessor = make_pre_post_processors(
        policy.config,
        pretrained_path=checkpoint,
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    return policy, preprocessor, postprocessor


def is_stacked(sim: SimRobot) -> tuple[bool, float, float, float]:
    p_red, _ = sim.block_pose("red")
    p_blue, _ = sim.block_pose("blue")
    xy_dist = float(np.hypot(*(p_red[:2] - p_blue[:2])))
    dz = float(p_red[2] - p_blue[2])
    grip = float(sim.joints()[5])
    ok = (xy_dist < 0.020) and (p_red[2] > 0.030) and (abs(dz - HEIGHT) < 0.008) and (grip > 0.35)
    return ok, xy_dist, dz, grip


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seed", type=int, default=999)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--img-h", type=int, default=240)
    ap.add_argument("--img-w", type=int, default=320)
    ap.add_argument("--max-steps", type=int, default=120)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--task", default=TASK_TEXT)
    ap.add_argument("--n-action-steps", type=int, default=None)
    ap.add_argument("--out", default="results/smolvla_sim.json")
    ap.add_argument("--strip-out", default="smolvla_rollout.png")
    a = ap.parse_args()
    decim = max(1, round(50 / a.fps))

    t0 = time.perf_counter()
    policy, preprocessor, postprocessor = load_policy_and_processors(a.checkpoint, a.device)
    if a.n_action_steps is not None:
        policy.config.n_action_steps = int(a.n_action_steps)
    input_keys = list(policy.config.input_features.keys())
    print(
        "Loaded checkpoint:", a.checkpoint,
        "input_keys:", input_keys,
        "fps:", a.fps,
        "decim:", decim,
        "n_action_steps:", getattr(policy.config, "n_action_steps", None),
        flush=True,
    )

    cubes = ["red", "blue"]
    sim = SimRobot(cubes, mesh_collisions=False)
    follower = FakeFollower(sim)
    robot = RealRobot(cubes, dict(max_speed=1.2), follower=follower, realtime=False)
    agent = Agent(robot)
    spots = [c for c in agent.candidates() if abs(c[1]) < 0.085]
    rng = np.random.default_rng(a.seed)

    results = []
    step_ms = []
    saved_strip = False
    first_frames = []

    for ep in range(a.episodes):
        p_red, p_blue = random_spots(2, spots, rng)
        y_red = float(rng.uniform(-np.pi / 4, np.pi / 4))
        y_blue = float(rng.uniform(-np.pi / 4, np.pi / 4))
        sim.reset(
            {
                "red": (float(p_red[0]), float(p_red[1]), HEIGHT / 2, y_red),
                "blue": (float(p_blue[0]), float(p_blue[1]), HEIGHT / 2, y_blue),
            },
            q=LOOK,
        )
        policy.reset()
        ep_frames = []
        record_frames = (not saved_strip) or (ep == 0)
        ok = False
        stable = 0
        xy_dist = dz = grip = 0.0
        steps_used = 0

        for step in range(a.max_steps):
            if record_frames:
                ep_frames.append(sim.render("view", 360, 480))
            raw_batch = make_obs_batch(sim, follower, input_keys, a.task, a.device, a.img_h, a.img_w)
            batch = preprocessor(raw_batch)
            ts = time.perf_counter()
            with torch.inference_mode():
                act = policy.select_action(batch)
            act = postprocessor(act)
            step_ms.append(1e3 * (time.perf_counter() - ts))
            a_np = act.squeeze(0).detach().cpu().numpy()
            cmd = {f"{j}.pos": float(a_np[i]) for i, j in enumerate(JOINTS)}
            for _ in range(decim):
                follower.send_action(cmd)
            steps_used = step + 1
            ok, xy_dist, dz, grip = is_stacked(sim)
            if ok:
                stable += 1
                if stable >= 5:
                    break
            else:
                stable = 0

        if ep == 0:
            first_frames = ep_frames
        if ok and not saved_strip and a.strip_out:
            save_rollout_strip(ep_frames, Path(a.strip_out), f"SmolVLA sim ep {ep+1}: SUCCESS ({steps_used} steps)", fps=a.fps)
            saved_strip = True

        results.append(dict(ep=ep, ok=bool(ok), steps=steps_used, xy_mm=round(1000 * xy_dist, 1), dz_mm=round(1000 * dz, 1), grip=round(grip, 3)))
        print(f"ep {ep+1:2d}/{a.episodes}: ok={ok} steps={steps_used:3d} xy={1000*xy_dist:5.1f}mm dz={1000*dz:5.1f}mm grip={grip:.2f}", flush=True)

    if not saved_strip and first_frames and a.strip_out:
        save_rollout_strip(first_frames, Path(a.strip_out), f"SmolVLA sim ep 1: FAIL (0/{a.episodes})", fps=a.fps)

    sim.close()
    wins = sum(int(r["ok"]) for r in results)
    summary = dict(
        checkpoint=str(a.checkpoint),
        task=a.task,
        seed=a.seed,
        max_steps=a.max_steps,
        n_action_steps=int(getattr(policy.config, "n_action_steps", 0)),
        input_keys=input_keys,
        success=wins,
        trials=a.episodes,
        ci95=wilson(wins, a.episodes),
        median_ms_per_step=round(float(np.median(step_ms)), 2) if step_ms else 0.0,
        wall_s=round(time.perf_counter() - t0, 1),
        episodes=results,
    )
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=1) + "\n")
    print(f"SUMMARY: {wins}/{a.episodes} ({100*wins/a.episodes:.1f}%) CI95={summary['ci95']} median={summary['median_ms_per_step']}ms/step wall={summary['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
