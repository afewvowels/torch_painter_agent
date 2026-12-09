"""
Painter, batched on the GPU: thousands of canvases advance together, one decision each per step.

Same rules as painter/rules.py (check_env.py proves it), and the same dip-then-paint rhythm as the Unity
agent: every stroke is two decisions, a DIP (pick a paint) then a PAINT (pick shape and box with that paint).
All canvases start on a dip and every painting ends on a paint, so the whole batch is always in the same
phase, and `painting` is one flag for everyone.

Targets come from a scene bank (rules.scene_bank) made on the CPU, refreshed a slice at a time. The trainer
stores only the compact state (target, canvas and a few numbers, about 4.6 KB a decision) and rebuilds the
observations with make_obs when it trains, so a big rollout fits on a 12 GB card.
"""
import math
import numpy as np
import torch
import torch.nn.functional as F

from . import rules as R

H, W, K = R.H, R.W, R.SLOTS


def make_obs(target, canvas, left, budget, comp, painting, brush):
    """Builds what the agent sees, for a batch. target/canvas: (B, H, W) int8 (canvas -1 = unpainted);
    left/budget/brush: (B,) long (brush -1 before the first dip); comp: (B,) float; painting: (B,) bool.
    Returns picture (B, 17, H, W), vector (B, 813) and action mask (B, 111), all float32.
    Matches rules.picture / rules.vector / rules.action_mask."""
    dev = target.device
    t = target.long()
    cv = canvas.long()
    ar = torch.arange(K, device=dev).view(1, K, 1, 1)
    tgt1 = t.unsqueeze(1) == ar                       # (B, 8, H, W)
    can1 = cv.unsqueeze(1) == ar
    wrong = (cv != t).unsqueeze(1)
    pic = torch.cat([tgt1, can1, wrong], 1).float()

    need = tgt1 & ~can1                                # target has slot k here and the canvas doesn't
    rows = need.sum(3).float() / W                     # (B, 8, H)
    cols = need.sum(2).float() / H                     # (B, 8, W)
    prof = torch.cat([rows, cols], 2).reshape(t.shape[0], K * (H + W))
    head = torch.stack([left.float() / budget.float(), left.float() / R.MAX_BUDGET,
                        budget.float() / R.MAX_BUDGET, comp.float(), painting.float()], 1)
    brush1 = F.one_hot(brush.clamp(min=0), K).float() * (brush >= 0).float().unsqueeze(1)
    vec = torch.cat([head, brush1, prof], 1)

    need_any = need.flatten(2).any(2)                  # (B, 8) paints still needed
    present = tgt1.flatten(2).any(2)
    nothing = ~need_any.any(1, keepdim=True)
    dip_slots = torch.where(nothing, present, need_any).float()
    slots = torch.where(painting.unsqueeze(1), brush1, dip_slots)
    parts = []
    for i, n in enumerate(R.BRANCHES):
        if i == 1:
            parts.append(slots)
            continue
        pinned = torch.zeros(n, device=dev); pinned[0] = 1
        free = torch.ones(n, device=dev)
        parts.append(torch.where(painting.unsqueeze(1), free.expand(len(t), n), pinned.expand(len(t), n)))
    return pic, vec, torch.cat(parts, 1)


class SceneBank:
    """Targets for the current complexity, kept on the GPU; a slice is regenerated now and then for variety."""

    def __init__(self, size, device, seed=0):
        self.size, self.dev = size, device
        self.rng = np.random.default_rng(seed)
        self.c = None
        self.data = None
        self.cursor = 0

    def set_complexity(self, c):
        if c == self.c:
            return
        self.c = c
        self.data = torch.from_numpy(R.scene_bank(c, self.size, int(self.rng.integers(1 << 31)))).to(self.dev)
        self.cursor = 0

    def refresh(self, n):
        """Replaces n scenes (round robin) with new ones."""
        n = min(n, self.size)
        idx = (self.cursor + torch.arange(n)) % self.size
        new = R.scene_bank(self.c, n, int(self.rng.integers(1 << 31)))
        self.data[idx.to(self.dev)] = torch.from_numpy(new).to(self.dev)
        self.cursor = int((self.cursor + n) % self.size)

    def sample(self, n, gen):
        return self.data[torch.randint(self.size, (n,), device=self.dev, generator=gen)]


class PainterEnv:
    def __init__(self, n, device, complexity=0.0, bank_size=50_000, seed=0, budget_override=0):
        self.n, self.dev = n, device
        self.gen = torch.Generator(device=device).manual_seed(seed)
        self.bank = SceneBank(bank_size, device, seed)
        self.complexity = complexity
        self.budget_override = budget_override
        self.bank.set_complexity(complexity)
        # Pixel centres and grid lines, float64, computed by numpy exactly as the reference rules compute them
        # and uploaded as tables. (On the GPU, PyTorch divides by a plain number as "times its reciprocal",
        # which can differ in the last bit; about 1 in 5 triangle strokes has a pixel centre exactly on its
        # slope, and that last bit decides whether the pixel is painted.)
        f64 = dict(device=device, dtype=torch.float64)
        self.cu = torch.tensor((np.arange(W) + 0.5) / W, **f64).view(1, 1, W)
        self.cv = torch.tensor((np.arange(H) + 0.5) / H, **f64).view(1, H, 1)
        self.gx_lo = torch.tensor(np.arange(R.GX) / R.GX, **f64)        # left edge of column cell k
        self.gx_hi = torch.tensor((np.arange(R.GX) + 1) / R.GX, **f64)  # right edge
        self.gy_lo = torch.tensor(np.arange(R.GY) / R.GY, **f64)
        self.gy_hi = torch.tensor((np.arange(R.GY) + 1) / R.GY, **f64)

        self.target = torch.zeros(n, H, W, dtype=torch.int8, device=device)
        self.canvas = torch.full((n, H, W), R.UNPAINTED, dtype=torch.int8, device=device)
        self.worth = torch.zeros(n, H, W, device=device)
        self.left = torch.zeros(n, dtype=torch.long, device=device)
        self.budget = torch.ones(n, dtype=torch.long, device=device)
        self.comp = torch.zeros(n, device=device)
        self.brush = torch.full((n,), -1, dtype=torch.long, device=device)
        self.score = torch.zeros(n, dtype=torch.float64, device=device)
        self.idle = torch.zeros(n, dtype=torch.long, device=device)
        self.wasted = torch.zeros(n, dtype=torch.long, device=device)
        self.painting = False
        self.reset(torch.arange(n, device=device))

    # ------------------------------------------------------------ episodes
    def set_complexity(self, c):
        """New lesson: new scenes from the next reset on (paintings under way finish as they are)."""
        self.complexity = c
        self.bank.set_complexity(c)

    def sample_budget(self, m):
        """rules.sample_budget, batched: 0.35x to 2x the lesson's typical budget, log-even, clamped 3..96."""
        if self.budget_override:
            return torch.full((m,), int(self.budget_override), dtype=torch.long, device=self.dev)
        base = R.budget(self.complexity)
        u = torch.rand(m, device=self.dev, generator=self.gen)
        k = torch.exp(math.log(0.35) + u * (math.log(2.0) - math.log(0.35)))
        return torch.round(base * k).long().clamp(R.MIN_BUDGET, R.MAX_BUDGET)

    def reset(self, ids):
        m = len(ids)
        if m == 0:
            return
        tgt = self.bank.sample(m, self.gen)
        self.target[ids] = tgt
        self.canvas[ids] = R.UNPAINTED
        self.worth[ids] = self.weights(tgt)
        b = self.sample_budget(m)
        self.budget[ids] = b
        self.left[ids] = b
        self.comp[ids] = self.complexity
        self.brush[ids] = -1
        self.score[ids] = 0
        self.idle[ids] = 0
        self.wasted[ids] = 0

    @staticmethod
    def weights(target):
        """rules.weights, batched: half the worth over the pixels, half over the slots present. Sums to 1."""
        t = target.long()
        m = t.shape[0]
        flat = t.view(m, -1)
        counts = torch.zeros(m, K, device=t.device).scatter_add_(1, flat, torch.ones_like(flat, dtype=torch.float))
        distinct = (counts > 0).sum(1, keepdim=True).float()
        per_pixel = counts.gather(1, flat)
        return (0.5 / (H * W) + 0.5 / (distinct * per_pixel)).view(m, H, W)

    # ------------------------------------------------------------ the brush
    def cover(self, shape, l, r, t, b):
        """Pixels each stroke covers: (N, H, W) bool. Boxes from grid picks, like rules.box_from_action."""
        u0 = self.gx_lo[torch.minimum(l, r)].view(-1, 1, 1)
        u1 = self.gx_hi[torch.maximum(l, r)].view(-1, 1, 1)
        v0 = self.gy_lo[torch.minimum(t, b)].view(-1, 1, 1)
        v1 = self.gy_hi[torch.maximum(t, b)].view(-1, 1, 1)
        cu, cv = self.cu, self.cv
        rect = (cu >= u0) & (cu < u1) & (cv >= v0) & (cv < v1)
        mx, my = (u0 + u1) * 0.5, (v0 + v1) * 0.5
        rx = ((u1 - u0) * 0.5).clamp(min=1e-6)
        ry = ((v1 - v0) * 0.5).clamp(min=1e-6)
        ell = ((cu - mx) / rx) ** 2 + ((cv - my) / ry) ** 2 <= 1.0
        tt = (cv - v0) / (v1 - v0).clamp(min=1e-6)
        tri = (tt >= 0) & (tt < 1) & ((cu - mx).abs() <= rx * tt)
        s = shape.view(-1, 1, 1)
        return torch.where(s == R.RECT, rect, torch.where(s == R.ELLIPSE, ell, tri))

    # ------------------------------------------------------------ stepping
    def obs(self):
        p = torch.full((self.n,), self.painting, dtype=torch.bool, device=self.dev)
        return make_obs(self.target, self.canvas, self.left, self.budget, self.comp, p, self.brush)

    def state(self):
        """The compact state the trainer stores (make_obs rebuilds the observations from it)."""
        return dict(target=self.target.clone(), canvas=self.canvas.clone(), left=self.left.clone(),
                    budget=self.budget.clone(), comp=self.comp.clone(), brush=self.brush.clone(),
                    painting=torch.full((self.n,), self.painting, dtype=torch.bool, device=self.dev))

    def step(self, act):
        """act: (N, 6) long. Returns reward (N,), done (N,) and a dict of finished-episode stats (or None)."""
        if not self.painting:
            self.brush = act[:, 1].clone()                 # dip
            self.painting = True
            z = torch.zeros(self.n, device=self.dev)
            return z, torch.zeros(self.n, dtype=torch.bool, device=self.dev), None

        self.painting = False
        brush = self.brush
        cov = self.cover(act[:, 0], act[:, 2], act[:, 3], act[:, 4], act[:, 5])
        was = self.canvas == self.target
        work_left = (~was).flatten(1).any(1)
        changed = (cov & (self.canvas.long() != brush.view(-1, 1, 1))).flatten(1).any(1)
        self.canvas = torch.where(cov, brush.view(-1, 1, 1).to(torch.int8), self.canvas)
        now = self.canvas == self.target
        delta = ((now.float() - was.float()) * self.worth).flatten(1).sum(1)
        idle = ~changed & work_left
        reward = delta - R.IDLE_COST * idle.float()
        self.score += delta.double()
        self.idle += idle.long()
        self.wasted += (delta <= 1e-9).long()
        self.left -= 1
        done = self.left <= 0

        info = None
        ids = done.nonzero().squeeze(1)
        if len(ids):
            match = (self.canvas[ids] == self.target[ids]).flatten(1).float().mean(1)
            b = self.budget[ids].float()
            info = dict(score=self.score[ids].float(), match=match, idle=self.idle[ids].float() / b,
                        wasted=self.wasted[ids].float() / b, budget=b, complexity=self.comp[ids].clone())
            self.reset(ids)
        return reward, done, info
