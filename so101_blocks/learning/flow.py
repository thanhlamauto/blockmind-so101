"""Flow-matching policy over action chunks, small enough to train on a laptop CPU.

Same recipe as the action heads of SmolVLA / pi0, without the vision-language backbone:
x_t = (1 - t) * noise + t * actions, and the network predicts v = actions - noise.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn

from .env import ACT_DIM, MAX_STEPS, OBS_DIM

HORIZON, EXECUTE = 16, 8
PAN_AXIS = np.array([0.0388, 0.0])


class Net(nn.Module):
    def __init__(self, width=384, depth=4):
        super().__init__()
        self.register_buffer("freq", 2 ** torch.arange(6).float() * torch.pi)
        d = HORIZON * ACT_DIM
        self.inp = nn.Linear(d + OBS_DIM + 12, width)
        self.blocks = nn.ModuleList(nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width)) for _ in range(depth))
        self.out = nn.Linear(width, d)

    def forward(self, x, t, obs):
        e = t[:, None] * self.freq
        h = self.inp(torch.cat([x.flatten(1), obs, e.sin(), e.cos()], 1))
        for b in self.blocks:
            h = h + b(h)
        return self.out(h).view(-1, HORIZON, ACT_DIM)


def make_chunks(demos):
    """Actions are stored relative to the current joint command."""
    O, A, C = [], [], []
    for obs, act in demos:
        pad = np.concatenate([act, np.repeat(act[-1:], HORIZON, 0)])
        for i in range(len(obs)):
            O.append(obs[i]); A.append(pad[i:i + HORIZON]); C.append(act[max(i - 1, 0)] if i else obs[0][:6])
    return np.array(O), np.array(A), np.array(C)


def rotate_batch(O, A, C, delta):
    """Spin the whole scene about the arm's pan axis. The physics does not change, so every
    demonstration is also a valid demonstration at any other angle."""
    O, A, C = O.clone(), A.clone(), C.clone()
    c, s = delta.cos(), delta.sin()
    ax = torch.tensor(PAN_AXIS, dtype=O.dtype)

    def rot(v, about):
        v = v - about
        return torch.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1]], 1) + about
    O[:, 7:9], O[:, 12:14] = rot(O[:, 7:9], ax), rot(O[:, 12:14], ax)
    O[:, 14:16] = O[:, 12:14] - O[:, 7:9]
    c4, s4, sy, cy = (4 * delta).cos(), (4 * delta).sin(), O[:, 10].clone(), O[:, 11].clone()
    O[:, 10], O[:, 11] = sy * c4 + cy * s4, cy * c4 - sy * s4
    O[:, 0] -= delta                         # positive pan turns the arm clockwise
    A[:, :, 0] -= delta[:, None]
    C[:, 0] -= delta
    return O, A, C


class Policy:
    def __init__(self, net, stats, kind="flow"):
        self.net, self.kind = net, kind
        self.om, self.os, self.as_ = stats

    @torch.no_grad()
    def chunk(self, obs, cmd, steps=10, cache=1, forecast=False, gen=None):
        """Absolute joint targets (HORIZON, 6) and the number of network evaluations.

        cache=k evaluates the network only every k-th Euler step. In between it reuses the last
        velocity, or extrapolates it linearly from the last two when forecast=True. This is a
        generic baseline and the place to plug in LinCache.
        """
        o = (torch.as_tensor(obs, dtype=torch.float32)[None] - self.om) / self.os
        if self.kind == "mse":
            x, n = self.net(torch.zeros(1, HORIZON, ACT_DIM), torch.zeros(1), o), 1
        else:
            x, n, hist = torch.randn(1, HORIZON, ACT_DIM, generator=gen), 0, []
            for i in range(steps):
                if i % cache == 0:
                    v = self.net(x, torch.full((1,), i / steps), o)
                    hist, n = (hist + [(i, v)])[-2:], n + 1
                elif forecast and len(hist) == 2:
                    (i0, v0), (i1, v1) = hist
                    v = v1 + (v1 - v0) * (i - i1) / (i1 - i0)
                x = x + v / steps
        return (x[0] * self.as_).numpy() + np.asarray(cmd), n

    def save(self, path):
        torch.save(dict(net=self.net.state_dict(), stats=(self.om, self.os, self.as_), kind=self.kind), path)

    @classmethod
    def load(cls, path):
        d = torch.load(path, weights_only=True)
        net = Net()
        net.load_state_dict(d["net"])
        return cls(net.eval(), d["stats"], d["kind"])


def train(demos, iters=6000, batch=256, lr=1e-3, rotate=False, kind="flow", seed=0, log=None) -> Policy:
    torch.manual_seed(seed)
    O, A, C = (torch.tensor(x, dtype=torch.float32) for x in make_chunks(demos))
    g = torch.Generator().manual_seed(seed)

    def get(n):
        i = torch.randint(len(O), (n,), generator=g)
        o, a, c = O[i], A[i], C[i]
        if rotate:
            # Spin by a random angle that keeps cube and target inside the task's workspace.
            ang = torch.stack([torch.atan2(o[:, i + 1] - PAN_AXIS[1], o[:, i] - PAN_AXIS[0]) for i in (7, 12)])
            lo, hi = (-0.78 - ang.min(0)[0]).clamp(max=0), (0.78 - ang.max(0)[0]).clamp(min=0)
            o, a, c = rotate_batch(o, a, c, lo + (hi - lo) * torch.rand(n, generator=g))
        return o, a - c[:, None]
    o, a = get(20000)
    stats = (o.mean(0), o.std(0).clamp(min=1e-3), a.std((0, 1)).clamp(min=1e-3))
    net = Net()
    ema = Net(); ema.load_state_dict(net.state_dict())
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=iters, pct_start=0.05)
    for it in range(iters):
        o, a = get(batch)
        o, a = (o - stats[0]) / stats[1], a / stats[2]
        if kind == "mse":
            loss = (net(torch.zeros_like(a), torch.zeros(batch), o) - a).square().mean()
        else:
            t, z = torch.rand(batch), torch.randn_like(a)
            x = z + t[:, None, None] * (a - z)
            loss = (net(x, t, o) - (a - z)).square().mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        with torch.no_grad():
            d = min(0.999, (it + 1) / (it + 10))
            for p, q in zip(ema.parameters(), net.parameters()):
                p.lerp_(q, 1 - d)
        if log and it % log == 0:
            print(it, round(loss.item(), 4), flush=True)
    return Policy(ema.eval(), stats, kind)


def evaluate(policy, env, trials=100, seed=10_000, **kw):
    """Success count on held-out scenes, network evaluations per chunk and ms per chunk."""
    wins, ms, nfe = 0, [], 0
    env.rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(trials):
        obs, k, done = env.reset(), 0, False
        while k < MAX_STEPS and not done:
            t0 = time.perf_counter()
            acts, nfe = policy.chunk(obs, env.cmd, gen=gen, **kw)
            ms.append(1e3 * (time.perf_counter() - t0))
            for a in acts[:EXECUTE]:
                env.step(a)
                k += 1
            obs, done = env.obs(), env.success()
        wins += done
    return wins, nfe, float(np.median(ms))
