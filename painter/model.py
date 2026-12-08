"""
The Painter's brain: a small conv net for the picture, an MLP for the 813 numbers, and seven heads.

What's different from ML-Agents' ResNet + dense layers: the box heads are lined up with the brush's grid.
The trunk shrinks the 64 x 36 picture to exactly 32 x 18, one cell per 2 x 2-pixel grid cell, and each
column (or row) pick gets its own score from the features in that column (or row), plus the brain's overall
summary (which knows the brush's paint and what's left to do). So "put the left edge at column 7" is read
straight off column 7, instead of being decoded from a flattened vector.

Outputs logits in the action branch order: shape (3), slot (8), column a (18), column b (18), row a (32),
row b (32), and a value estimate.
"""
import inspect

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import rules as R


class Res(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.a = nn.Conv2d(ch, ch, 3, padding=1)
        self.b = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return x + self.b(F.relu(self.a(F.relu(x))))


class LineHead(nn.Module):
    """Scores for picking an edge along one axis: one pair of logits (edge a, edge b) per grid line."""

    def __init__(self, ch, hidden):
        super().__init__()
        self.g = nn.Linear(hidden, 2 * ch)
        self.c1 = nn.Conv1d(2 * ch, ch, 3, padding=1)
        self.c2 = nn.Conv1d(ch, 2, 1)

    def forward(self, line, g):              # line: (B, 2ch, L) mean+max pooled features; g: (B, hidden)
        x = F.relu(line + self.g(g).unsqueeze(2))
        x = F.relu(self.c1(x))
        return self.c2(x)                    # (B, 2, L)


class PainterNet(nn.Module):
    def __init__(self, ch=64, hidden=512):
        super().__init__()
        self.stem = nn.Conv2d(R.PIC_CHANNELS, 32, 3, padding=1)          # 64 x 36
        self.down = nn.Conv2d(32, ch, 4, stride=2, padding=1)            # 32 x 18: the brush grid
        self.res = nn.Sequential(Res(ch), Res(ch))
        self.squeeze = nn.Conv2d(ch, 32, 3, stride=2, padding=1)         # 16 x 9, for the summary
        self.img = nn.Linear(32 * 16 * 9, hidden)
        self.vec = nn.Linear(R.VEC_SIZE, hidden)
        self.mix = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.shape = nn.Linear(hidden, 3)
        self.slot = nn.Linear(hidden, R.SLOTS)
        self.value = nn.Linear(hidden, 1)
        self.cols = LineHead(ch, hidden)
        self.rows = LineHead(ch, hidden)

    def forward(self, pic, vec):
        x = F.relu(self.stem(pic))
        grid = F.relu(self.res(self.down(x)))                             # (B, ch, 32, 18)
        s = F.relu(self.squeeze(grid)).flatten(1)
        g = self.mix(torch.cat([F.relu(self.img(s)), F.relu(self.vec(vec))], 1))
        col_line = torch.cat([grid.mean(2), grid.amax(2)], 1)             # (B, 2ch, 18)
        row_line = torch.cat([grid.mean(3), grid.amax(3)], 1)             # (B, 2ch, 32)
        cols = self.cols(col_line, g)
        rows = self.rows(row_line, g)
        logits = torch.cat([self.shape(g), self.slot(g), cols[:, 0], cols[:, 1], rows[:, 0], rows[:, 1]], 1)
        return logits, self.value(g).squeeze(1)


def split(x):
    """(B, 111) -> list of the 6 branches."""
    return list(torch.split(x, R.BRANCHES, dim=1))


def masked_branches(logits, mask):
    return [l.masked_fill(m < 0.5, -1e8) for l, m in zip(split(logits), split(mask))]


def sample(logits, mask, deterministic=False):
    """Actions (B, 6), their total log-probability (B,) and total entropy (B,)."""
    acts, logp, ent = [], 0, 0
    for l in masked_branches(logits, mask):
        lp = F.log_softmax(l, 1)
        a = lp.argmax(1) if deterministic else torch.distributions.Categorical(logits=lp).sample()
        acts.append(a)
        logp = logp + lp.gather(1, a.unsqueeze(1)).squeeze(1)
        ent = ent - (lp.exp() * lp).sum(1)
    return torch.stack(acts, 1), logp, ent


def evaluate(logits, mask, acts):
    """Total log-probability and entropy of given actions under masked logits."""
    logp, ent = 0, 0
    for i, l in enumerate(masked_branches(logits, mask)):
        lp = F.log_softmax(l, 1)
        logp = logp + lp.gather(1, acts[:, i:i + 1]).squeeze(1)
        ent = ent - (lp.exp() * lp).sum(1)
    return logp, ent


class MLAgentsExport(nn.Module):
    """Wraps the net in ML-Agents' ONNX interface (inputs obs_0, obs_1, action_masks; outputs version_number,
    memory_size, discrete_actions, discrete_action_output_shape, deterministic_discrete_actions), so the file
    drops into the Unity scene's Model field and runs in sim/painter/painter_brain.py. Both action outputs are
    the most likely action: a painting is meant to be watched, not sampled."""

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.version_number = nn.Parameter(torch.tensor([3.0]), requires_grad=False)
        self.memory_size = nn.Parameter(torch.tensor([0.0]), requires_grad=False)
        self.discrete_shape = nn.Parameter(torch.tensor([[float(n) for n in R.BRANCHES]]), requires_grad=False)

    def forward(self, obs_0, obs_1, action_masks):
        logits, _ = self.net(obs_0, obs_1)
        acts = [l.argmax(1, keepdim=True) for l in masked_branches(logits, action_masks)]
        a = torch.cat(acts, 1)
        return self.version_number, self.memory_size, a, self.discrete_shape, a


def export_onnx(net, path, opset=13):
    net = net.eval()
    dev = next(net.parameters()).device
    wrap = MLAgentsExport(net).to(dev).eval()
    dummy = (torch.zeros(1, R.PIC_CHANNELS, R.H, R.W, device=dev), torch.zeros(1, R.VEC_SIZE, device=dev),
             torch.ones(1, R.MASK_SIZE, device=dev))
    extra = {}
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        extra["dynamo"] = False          # newer PyTorch defaults to a different exporter; keep the classic one
    torch.onnx.export(
        wrap, dummy, path, opset_version=opset, **extra,
        input_names=["obs_0", "obs_1", "action_masks"],
        output_names=["version_number", "memory_size", "discrete_actions", "discrete_action_output_shape",
                      "deterministic_discrete_actions"],
        dynamic_axes={"obs_0": {0: "batch"}, "obs_1": {0: "batch"}, "action_masks": {0: "batch"},
                      "discrete_actions": {0: "batch"}, "deterministic_discrete_actions": {0: "batch"}})
