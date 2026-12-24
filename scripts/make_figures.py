"""Draw results/figures.png and report/figures/*.pdf from the JSON files written by the experiments."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT,
                     "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "axes.axisbelow": True, "font.family": "DejaVu Sans"})


def load(n):
    return json.load(open(Path("results") / n))


def wilson(k, n):
    from math import sqrt
    p, z = k / n, 1.96
    c, h, d = p + z * z / (2 * n), z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)), 1 + z * z / n
    return (c - h) / d, (c + h) / d


def line(ax, x, y, color, label, err=None, dy=0):
    if err is not None:
        ax.vlines(x, *err, color=color, lw=1.5, alpha=0.45)
    ax.plot(x, y, color=color, lw=2, marker="o", ms=7, mec="white", mew=1.5, label=label, clip_on=False, zorder=3)
    ax.annotate(label, (x[-1], y[-1]), xytext=(9, dy), textcoords="offset points", va="center", color=INK, fontsize=9)


def search(ax):
    s = load("search.json")
    for name, col, lab in (("UCS", AQUA, "UCS"), ("A* + goals", ORANGE, "A*, goal count"), ("A* + towers", BLUE, "A*, tower heuristic")):
        r = [q for q in s if q["algorithm"] == name]
        line(ax, [q["blocks"] for q in r], [q["expanded"] for q in r], col, lab, dy=5 if "goal" in lab else -4 if "tower" in lab else 0)
    ax.set(yscale="log", xticks=[3, 4, 5], xlim=(2.8, 6.2), xlabel="cubes", ylabel="states expanded (mean of 20, log scale)")
    ax.set_title("Informed search expands far fewer states", loc="left", fontsize=11)


def csp(ax):
    r = load("csp.json")
    for m, col, lab, dy in (("plain backtracking", "#9c9c9c", "plain", 7), ("forward checking", AQUA, "forward checking", -7),
                            ("MRV", ORANGE, "MRV", 0), ("MRV + forward checking", BLUE, "MRV + forward checking", 0)):
        q = [x for x in r if x["method"] == m]
        line(ax, [x["slots"] for x in q], [x["median_assignments"] for x in q], col, lab, dy=dy)
    ax.axhline(20000, color=AXIS, lw=1, ls="--", zorder=1)
    ax.set(yscale="log", xticks=[4, 6, 7, 8, 9], xlim=(3.8, 12.2), xlabel="slots to place", ylabel="assignments tried\n(median of 20, cap 20k)")
    ax.set_title("Placing free slots: start with the hardest one", loc="left", fontsize=11)


def agent(ax):
    r = load("agent.json")
    lab = ["follows the plan blindly", "looks after every move"]
    for k, (dist, col, nm) in enumerate(((False, BLUE, "nobody interferes"), (True, ORANGE, "someone moves a cube"))):
        q = [next(x for x in r if x["disturbed"] == dist and x["closed_loop"] == cl) for cl in (False, True)]
        x = np.arange(2) + (k - 0.5) * 0.36
        h = [100 * t["success"] / t["trials"] for t in q]
        ax.bar(x, h, 0.33, color=col, label=nm)
        for xi, hi, t in zip(x, h, q):
            ax.vlines(xi, 100 * t["ci95"][0], 100 * t["ci95"][1], color=INK, lw=1.2)
            ax.text(xi, 103, f"{t['success']}/{t['trials']}", ha="center", fontsize=9)
    ax.set(xticks=[0, 1], xticklabels=lab, ylim=(0, 128), yticks=[0, 25, 50, 75, 100], ylabel="tasks finished (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=9)
    ax.set_title("Looking again makes the agent robust", loc="left", fontsize=11)


def demos(ax):
    r = [q for q in load("bc_data.json") if q["kind"] == "flow"]
    for rot, col, nm in ((False, BLUE, "flow matching"), (True, ORANGE, "flow + rotations")):
        ns = sorted({q["demos"] for q in r})
        y, lo, hi = [], [], []
        for n in ns:
            q = [z for z in r if z["demos"] == n and z["rotate"] == rot]
            k, t = sum(z["success"] for z in q), sum(z["trials"] for z in q)
            w = wilson(k, t)
            y.append(100 * k / t); lo.append(100 * w[0]); hi.append(100 * w[1])
        line(ax, ns, y, col, nm, (lo, hi), dy=8 if rot else -8)
    k, t = next((q["success"], q["trials"]) for q in load("bc_data.json") if q["kind"] == "mse")
    ax.vlines([200], *[[100 * w] for w in wilson(k, t)], color=AQUA, lw=1.5, alpha=0.45)
    ax.plot([200], [100 * k / t], color=AQUA, marker="D", ms=8, mec="white", mew=1.5, zorder=4, clip_on=False)
    ax.annotate("plain regression", (200, 100 * k / t), xytext=(9, 0), textcoords="offset points", va="center", color=INK, fontsize=9)
    ax.set(xscale="log", xticks=ns, ylim=(0, 100), xlim=(9, 640), xlabel="demonstrations", ylabel="success (%)")
    ax.set_xticks(ns, [str(n) for n in ns]); ax.minorticks_off()
    ax.set_title("Imitation learning: how many demos are needed", loc="left", fontsize=11)


def steps(ax):
    r = load("bc_steps.json")
    plain = [q for q in r if "cache" not in q]
    line(ax, [q["nfe"] for q in plain], [100 * q["success"] / q["trials"] for q in plain], BLUE, "fewer Euler steps",
         ([100 * q["ci95"][0] for q in plain], [100 * q["ci95"][1] for q in plain]), dy=0)
    for fc, col, nm in ((False, ORANGE, "reuse velocity"), (True, AQUA, "extrapolate velocity")):
        q = [z for z in r if z.get("cache") and z["forecast"] == fc]
        ax.scatter([z["nfe"] * (1.06 if fc else 0.94) for z in q], [100 * z["success"] / z["trials"] for z in q], s=70, color=col,
                  edgecolor="white", lw=1.5, zorder=4, marker="s" if fc else "D", label=nm + " (10 steps)")
    ax.set(xscale="log", ylim=(0, 100), xlim=(0.9, 60), xlabel="network evaluations per action chunk", ylabel="success (%)")
    ax.set_xticks([1, 2, 3, 5, 10, 20], ["1", "2", "3", "5", "10", "20"]); ax.minorticks_off()
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    ax.set_title("Flow matching: cheap inference baselines", loc="left", fontsize=11)


def rl(ax):
    """The three test conditions are all near 100 %, so plot the one parameter that does matter."""
    r, t = load("rl_stress.json"), load("rl_test.json")
    for p, col, nm, dy in (("lift_random_s0", ORANGE, "randomised physics", 0), ("lift_none_s0", BLUE, "one fixed physics", 0)):
        q = [next(z for z in t if z["policy"] == p and z["test"] == "nominal") | {"value": 0}]
        q += [z for z in r if z["policy"] == p and z["parameter"] == "noise"]
        ci = [wilson(z["success"], z["trials"]) for z in q]
        line(ax, [1000 * z["value"] for z in q], [100 * z["success"] / z["trials"] for z in q], col, nm, ([100 * c[0] for c in ci], [100 * c[1] for c in ci]), dy=dy)
    ax.set(ylim=(0, 104), xlim=(-1, 33), xticks=[0, 5, 10, 20], xlabel="noise on the cube position (mm)", ylabel="cube held 6 cm up (%)")
    ax.set_title("RL: lifting with a noisy cube position", loc="left", fontsize=11)


def improve(ax):
    r = load("self_improve.json")
    for g, col, nm, dy in (("random + rotation", AQUA, "new scenes + rotations", 5), ("random scenes", ORANGE, "new scenes", -5), ("own failures", BLUE, "rescued failures", -5)):
        ns = sorted({q["demos"] for q in r})
        vals = [[100 * q["success"] / q["trials"] for q in r if q["group"] == g and q["demos"] == n] for n in ns]
        for n, v in zip(ns, vals):
            ax.scatter([n] * len(v), v, s=16, color=col, alpha=0.45, linewidths=0, zorder=2)
        line(ax, ns, [float(np.mean(v)) for v in vals], col, nm, dy=dy)
    ax.set(ylim=(0, 104), xlim=(20, 152), xticks=ns, xlabel="demonstrations", ylabel="success on 200 new scenes (%)")
    ax.set_title("Few demonstrations: rotate each one", loc="left", fontsize=11)


def lowlevel_noise(ax):
    """Head-to-head pose-noise stress test for all Step-6 controllers on the same 25 mm cube lift criterion."""
    r, t = load("rl_stress.json"), load("rl_test.json")
    ll = load("lowlevel_noise.json")
    series = [
        ("PPO + DR", "#029E73", "PPO + DR (RL)", 4),
        ("PPO (fixed)", "#0173B2", "PPO fixed (RL)", -4),
        ("il", "#DE8F05", "IL (50 rot. demos)", 0),
        ("ik", "#4B5563", "IK + trajectories", 0),
    ]
    for key, col, nm, dy in series:
        if key in ("PPO + DR", "PPO (fixed)"):
            p = "lift_random_s0" if key == "PPO + DR" else "lift_none_s0"
            q = [next(z for z in t if z["policy"] == p and z["test"] == "nominal") | {"value": 0.0}]
            q += [z for z in r if z["policy"] == p and z["parameter"] == "noise"]
            xs = [1000 * z["value"] for z in q]
            ys = [100 * z["success"] / z["trials"] for z in q]
            ci = [wilson(z["success"], z["trials"]) for z in q]
            err = ([100 * c[0] for c in ci], [100 * c[1] for c in ci])
        else:
            q = sorted([z for z in ll if z["controller"] == key], key=lambda z: z["noise_m"])
            xs = [1000 * z["noise_m"] for z in q]
            ys = [100 * z["lift"] / z["trials"] for z in q]
            err = ([100 * z["lift_ci95"][0] for z in q], [100 * z["lift_ci95"][1] for z in q])
        line(ax, xs, ys, col, nm, err, dy=dy)
    ax.set(ylim=(0, 104), xlim=(-1, 35), xticks=[0, 5, 10, 20],
           xlabel="noise on cube position (mm)", ylabel="cube lifted ≥ 6 cm (%)")
    ax.set_title("Low-level controllers under pose noise", loc="left", fontsize=11)


def uncalib_il(ax):
    """Uncalibrated nominal IK vs. model-free Flow Matching IL (50 rot. demos) under servo zero-offset."""
    rows = load("uncalib_il.json")
    biases = sorted({r["bias_deg"] for r in rows})
    for ctrl, col, nm, dy in (
        ("flow_il", "#029E73", "Flow IL (50 rot., no URDF)", 4),
        ("ik", "#4B5563", "IK (uncalibrated URDF)", -4),
    ):
        ys, lo, hi = [], [], []
        for b in biases:
            rs = [r for r in rows if r["controller"] == ctrl and r["bias_deg"] == b]
            k, t = sum(r["success"] for r in rs), sum(r["trials"] for r in rs)
            w = wilson(k, t)
            ys.append(100 * k / t); lo.append(100 * w[0]); hi.append(100 * w[1])
        line(ax, biases, ys, col, nm, (lo, hi), dy=dy)
    ax.set(ylim=(0, 104), xlim=(-0.4, 12.2), xticks=biases,
           xlabel="servo zero offset (°)", ylabel="pick & place success (%)")
    ax.set_title("Servo zero-offset: model-free IL vs. IK", loc="left", fontsize=11)


def main():
    panels = (search, csp, agent, demos, improve, rl)
    fig, axs = plt.subplots(2, 3, figsize=(15, 8.4), dpi=130)
    for ax, p in zip(axs.flat, panels):
        p(ax)
    fig.text(0.008, 0.008, "All results are from simulation. Vertical lines: 95% Wilson intervals. Small dots: single training runs.", color=SOFT, fontsize=9)
    fig.tight_layout(rect=(0, 0.025, 1, 1), h_pad=2.5, w_pad=2)
    fig.savefig("results/figures.png")
    out = Path("report/figures")
    out.mkdir(parents=True, exist_ok=True)
    for p in (*panels, steps, lowlevel_noise, uncalib_il):
        fig, ax = plt.subplots(figsize=(4.9, 3.4))
        p(ax)
        ax.set_title("", loc="left")                       # the report has captions
        fig.tight_layout()
        fig.savefig(out / f"{p.__name__}.pdf")
        plt.close(fig)


if __name__ == "__main__":
    main()
