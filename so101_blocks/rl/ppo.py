"""PPO in one file (clipped objective, GAE, observation normalisation)."""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn

from .lift import ACT, NOMINAL, OBS, T_MAX, VecLift


def mlp(out, gain):
    net = nn.Sequential(nn.Linear(OBS, 256), nn.Tanh(), nn.Linear(256, 128), nn.Tanh(), nn.Linear(128, out))
    for m in net:
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, 2 ** 0.5)
            nn.init.zeros_(m.bias)
    nn.init.orthogonal_(net[-1].weight, gain)
    return net


class Agent(nn.Module):
    def __init__(self):
        super().__init__()
        self.pi, self.v = mlp(ACT, 0.01), mlp(1, 1.0)
        self.logstd = nn.Parameter(torch.full((ACT,), -0.5))
        self.register_buffer("mean", torch.zeros(OBS))
        self.register_buffer("var", torch.ones(OBS))
        self.register_buffer("count", torch.tensor(1e-4))

    def norm(self, o):
        return ((o - self.mean) / (self.var + 1e-6).sqrt()).clamp(-8, 8)

    def update_stats(self, o):
        n, m, v = len(o), o.mean(0), o.var(0)
        d, tot = m - self.mean, self.count + n
        self.var.copy_((self.var * self.count + v * n + d ** 2 * self.count * n / tot) / tot)
        self.mean.add_(d * n / tot)
        self.count.copy_(tot)

    def dist(self, o):
        return torch.distributions.Normal(self.pi(self.norm(o)), self.logstd.clamp(-2.5, 0.5).exp())


def train(total=3_000_000, dr=NOMINAL, n=48, horizon=50, seed=0, epochs=5, minibatch=600, lr=3e-4,
          gamma=0.97, lam=0.95, log=None, init=None):
    torch.manual_seed(seed)
    env, ag = VecLift(n, dr, seed), Agent()
    if init is not None:                         # continue from another policy
        ag.load_state_dict(init)
        ag.count.clamp_(max=1e5)                 # let the observation statistics adapt
        ag.logstd.data.clamp_(min=-1.2)          # and explore again
    opt = torch.optim.Adam(ag.parameters(), lr=lr, eps=1e-5)
    o = torch.tensor(env.obs())
    iters, hist, t0 = total // (n * horizon), [], time.time()
    for it in range(iters):
        for g in opt.param_groups:
            g["lr"] = lr * max(0.1, 1 - it / iters)
        O, A, L, R, D, V = [], [], [], [], [], []
        lifted = 0.0
        ag.update_stats(o) if it == 0 and init is None else None
        with torch.no_grad():
            for _ in range(horizon):
                dist = ag.dist(o)
                a = dist.sample()
                O.append(o); A.append(a); L.append(dist.log_prob(a).sum(1)); V.append(ag.v(ag.norm(o))[:, 0])
                o2, r, d, lf = env.step(a.numpy())
                lifted += lf.mean() / horizon
                # Episodes end only by time-out, so the value of the next state is bootstrapped.
                o = torch.tensor(o2)
                R.append(torch.tensor(r, dtype=torch.float32)); D.append(torch.tensor(d))
            V.append(ag.v(ag.norm(o))[:, 0])
            adv, last = [], torch.zeros(n)
            for t in reversed(range(horizon)):
                nonterm = (~D[t]).float()
                nextv = torch.where(D[t], V[t], V[t + 1])
                last = R[t] + gamma * nextv - V[t] + gamma * lam * nonterm * last
                adv.append(last)
            adv = torch.stack(adv[::-1])
            ret = (adv + torch.stack(V[:-1])).flatten()
        O, A, L, adv = torch.cat(O), torch.cat(A), torch.cat(L), adv.flatten()
        for _ in range(epochs):
            for ix in torch.randperm(len(O)).split(minibatch):
                dist = ag.dist(O[ix])
                ratio = (dist.log_prob(A[ix]).sum(1) - L[ix]).exp()
                ad = (adv[ix] - adv[ix].mean()) / (adv[ix].std() + 1e-8)
                pl = -torch.min(ratio * ad, ratio.clamp(0.8, 1.2) * ad).mean()
                vl = (ag.v(ag.norm(O[ix]))[:, 0] - ret[ix]).square().mean()
                loss = pl + 0.5 * vl - 0.002 * dist.entropy().sum(1).mean()
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(ag.parameters(), 0.5)
                opt.step()
        ag.update_stats(O)
        hist.append((int((it + 1) * n * horizon), float(torch.stack(R).mean()), float(lifted)))
        if log and it % log == 0:
            print(f"{hist[-1][0]:>9d} steps  reward {hist[-1][1]:.3f}  time lifted {hist[-1][2]:.2f}  {time.time() - t0:.0f}s", flush=True)
    return ag, hist


@torch.no_grad()
def evaluate(ag, dr, episodes=200, seed=1234):
    """Fraction of episodes that end with the cube held 6 cm up."""
    env = VecLift(50, dr, seed)
    wins = n = 0
    while n < episodes:
        for i in range(env.n):
            env._reset(i)
        o = torch.tensor(env.obs())
        for _ in range(T_MAX - 1):
            o2, _, _, lf = env.step(ag.pi(ag.norm(o)).numpy())
            o = torch.tensor(o2)
        wins, n = wins + int(lf.sum()), n + env.n
    return wins, n
