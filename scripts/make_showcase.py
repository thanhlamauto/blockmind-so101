"""Render the README animations: what the arm does, what it sees and what it is thinking.

    python scripts/make_showcase.py agent     the planning agent, with someone moving a cube
    python scripts/make_showcase.py lift      the reinforcement-learning policy
    python scripts/make_showcase.py clone     the policy that imitates the planner
"""
import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
OUT = Path("media")
BG, PANEL, INK, SOFT = (13, 17, 23), (22, 27, 34), (230, 237, 243), (139, 148, 158)
RGB = dict(red=(248, 81, 73), green=(63, 185, 80), blue=(88, 140, 255), yellow=(240, 200, 40), purple=(190, 110, 230))


def font(size, bold=False):
    for f in (f"/usr/share/fonts/opentype/inter/Inter-{'Bold' if bold else 'Medium'}.otf",
              f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf"):
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default(size)


def save(frames, name, fps, gif_width=720, gif_fps=12):
    OUT.mkdir(exist_ok=True)
    mp4 = OUT / f"{name}.mp4"
    imageio.mimwrite(mp4, frames, fps=fps, quality=8, macro_block_size=8)
    import imageio_ffmpeg
    vf = f"fps={gif_fps},scale={gif_width}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-i", mp4, "-vf", vf, OUT / f"{name}.gif"], check=True)
    print(name, len(frames), "frames", round((OUT / f"{name}.gif").stat().st_size / 1e6, 1), "MB gif")


def agent_video():
    from so101_blocks import agent as A
    from so101_blocks.perception import cube_corners, detect
    from so101_blocks.sim import CUBE, SimRobot
    cubes = ["red", "green", "blue", "yellow"]
    r = SimRobot(cubes, pretty=False)
    r.reset({"red": (0.185, -0.085, CUBE / 2, 0.3), "yellow": (0.185, -0.085, 1.5 * CUBE, 0.3),
             "green": (0.215, 0.03, CUBE / 2, -0.4), "blue": (0.15, 0.115, CUBE / 2, 0.6)})
    ag = A.Agent(r)
    goal = [["blue", "green", "red"]]
    st = dict(mode="LOOK", plan=[], now=-1, note="", expanded=0)
    frames, tick = [], [0]
    send = r.send

    def compose():
        im = Image.new("RGB", (1000, 480), BG)
        im.paste(Image.fromarray(r.render("hero", 480, 640)), (0, 0))
        if st["mode"] == "LOOK":                      # outlines are the detector's own output on this frame
            wrist, cam = r.capture("wrist")
            found = detect(wrist, cubes, cam)
            for c, det in found.items():
                n = det.level()
                x, y, yaw, _ = det.fit(n)
                poly = cv2.convexHull(cam.project(cube_corners((x, y), n * CUBE, yaw)).astype(np.int32))
                cv2.polylines(wrist, [poly], True, (255, 255, 255), 4, cv2.LINE_AA)
        else:
            wrist = r.render("wrist", 240, 320)
        im.paste(Image.fromarray(wrist).resize((352, 264)), (648, 0))
        d = ImageDraw.Draw(im)
        d.text((658, 8), "wrist camera", font=font(14), fill=(20, 20, 20))
        d.rectangle((648, 272, 1000, 480), fill=PANEL)
        x = 664
        for m in ("LOOK", "PLAN", "ACT"):
            on = st["mode"] == m
            d.rounded_rectangle((x, 284, x + 78, 308), 12, fill=(35, 134, 54) if on else (48, 54, 61))
            d.text((x + 39, 296), m, font=font(13, True), fill=INK if on else SOFT, anchor="mm")
            x += 88
        y = 322
        for i, act in enumerate(st["plan"]):
            b, _, to = act.args
            col = INK if i == st["now"] else SOFT
            d.text((664, y), "✓" if i < st["now"] else f"{i + 1}", font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15), fill=(63, 185, 80) if i < st["now"] else col)
            d.rounded_rectangle((688, y + 2, 702, y + 16), 3, fill=RGB[b])
            d.text((710, y), "onto" if to in RGB else "onto the table", font=font(15, i == st["now"]), fill=col)
            if to in RGB:
                d.rounded_rectangle((752, y + 2, 766, y + 16), 3, fill=RGB[to])
            y += 25
        if st["expanded"]:
            d.text((664, 452), f"A* expanded {st['expanded']} states", font=font(13), fill=SOFT)
        if st["note"]:
            d.rounded_rectangle((14, 14, 30 + d.textlength(st["note"], font(17, True)), 48), 8, fill=(35, 134, 54) if "goal" in st["note"] else (158, 106, 3))
            d.text((22, 21), st["note"], font=font(17, True), fill=(255, 255, 255))
        return np.asarray(im)

    def hook(q):
        send(q)
        tick[0] += 1
        if tick[0] % 5 == 0:
            frames.append(compose())
    r.send = hook

    def hold(n):
        frames.extend([compose()] * n)

    look, execute, plan = ag.look, ag.execute, ag.plan

    def look2():
        st["mode"] = "LOOK"
        return look()

    def plan2(g):
        res = plan(g)
        done = st["plan"][:max(st["now"], 0)]
        st.update(mode="PLAN", plan=done + res.plan, now=len(done), expanded=res.expanded, note="")
        hold(14)
        return res

    def exec2(a):
        st["mode"] = "ACT"
        st["now"] = next(i for i, x in enumerate(st["plan"]) if x is a)
        ok = execute(a)
        return ok

    def after(n):
        if n == 2:
            r.set_block("green", 0.235, -0.045, CUBE / 2, 0.5)
            a = r.m.joint("free_green").dofadr[0]
            r.d.qvel[a:a + 6] = 0
            st["note"] = "someone takes the green cube away"
            hold(18)
        st["now"] = min(n, len(st["plan"]))
    ag.look, ag.execute, ag.plan = look2, exec2, plan2
    ok = ag.run(goal, [["red", "yellow"]], after_move=after)
    st.update(mode="ACT", now=len(st["plan"]), note="goal reached" if ok else "failed")
    ag.sk.move(ag.sk._tucked(0.9, 0.3))
    hold(30)
    print("goal reached:", ok, A.goal_true(r, goal), ag.stats)
    save(frames, "agent", 24)


def scene_picture():
    """Still picture for the report: a finished tower, and what the wrist camera sees."""
    from so101_blocks import agent as A
    from so101_blocks.perception import cube_corners, detect
    from so101_blocks.sim import CUBE, SimRobot
    cubes = ["blue", "green", "red", "yellow", "purple"]
    r = SimRobot(cubes, pretty=True)
    tower = {c: (0.205, 0.045, CUBE * (h + 0.5), 0.25) for h, c in enumerate(cubes[:3])}
    r.reset({**tower, "yellow": (0.17, -0.075, CUBE / 2, 0.6), "purple": (0.235, -0.04, CUBE / 2, -0.3)})
    ag, views = A.Agent(r), []
    for pan in A.LOOK_PANS[1:3]:
        q = A.LOOK.copy(); q[0] = pan
        ag.sk.move(q, settle=10)
        img, cam = r.capture("wrist")
        for det in detect(img, cubes, cam).values():
            n = det.level()
            x, y, yaw, _ = det.fit(n)
            poly = cv2.convexHull(cam.project(cube_corners((x, y), n * CUBE, yaw)).astype(np.int32))
            cv2.polylines(img, [poly], True, (255, 255, 255), 4, cv2.LINE_AA)
        views.append(cv2.resize(img, (476, 357), interpolation=cv2.INTER_AREA))
    ag.sk.move(ag.sk._tucked(0.55, 0.4), settle=10)
    right = np.vstack([views[0], np.full((6, 476, 3), 255, np.uint8), views[1]])
    left = r.render("hero", 720, 960)
    Path("report/figures").mkdir(parents=True, exist_ok=True)
    imageio.imwrite("report/figures/scene.png", np.hstack([left, np.full((720, 10, 3), 255, np.uint8), right]))


def policy_video(kind):
    frames = []
    if kind == "clone":
        import torch
        from so101_blocks.learning.env import MAX_STEPS, PickPlace
        from so101_blocks.learning.flow import EXECUTE, Policy
        pol, env = Policy.load("results/policies/few_random_rotation_50.pt"), PickPlace()
        env.rng, gen, wins = np.random.default_rng(10_000), torch.Generator().manual_seed(10_000), 0
        send, tick = env.r.send, [0]

        def hook(q):
            send(q); tick[0] += 1
            if tick[0] % 5 == 0:
                frames.append(env.r.render("hero", 360, 480))
        env.r.send = hook
        for _ in range(4):
            obs, k = env.reset(), 0
            while k < MAX_STEPS and not env.success():
                for a in pol.chunk(obs, env.cmd, gen=gen)[0][:EXECUTE]:
                    env.step(a); k += 1
                obs = env.obs()
            wins += env.success()
            frames.extend([frames[-1]] * 8)
        print("shown:", wins, "of 4 succeed")
    else:
        import mujoco
        import torch
        from so101_blocks.rl.lift import RANDOM, T_MAX, VecLift
        from so101_blocks.rl.ppo import Agent
        ag = Agent(); ag.load_state_dict(torch.load("results/policies/lift_random_s0.pt", weights_only=True))
        env = VecLift(1, RANDOM, 3)
        ren, wins = mujoco.Renderer(env.m[0], 360, 480), 0
        for _ in range(5):
            env._reset(0); env.t[0] = 0
            o = torch.tensor(env.obs())
            for _ in range(T_MAX - 1):
                with torch.no_grad():
                    o2, _, _, lf = env.step(ag.pi(ag.norm(o)).numpy())
                o = torch.tensor(o2)
                ren.update_scene(env.d[0], camera="hero")
                frames.append(ren.render().copy())
            wins += int(lf[0])
        print("shown:", wins, "of 5 succeed")
    save(frames, kind, 20, gif_width=420)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["agent", "lift", "clone", "scene"])
    a = ap.parse_args()
    {"agent": agent_video, "scene": scene_picture}.get(a.what, lambda: policy_video(a.what))()
