"""
The Painter's brain: a small conv net for the picture, an MLP for the 813 numbers, and the choice heads.

Box heads lined up with the grid: the trunk shrinks the 64 x 36 picture to exactly 32 x 18, one cell per
2 x 2-pixel brush cell, and each column (or row) gets its own score from the features at that column (or row),
plus the brain's overall summary (which knows the brush's paint and what's left to do).

Edges in order: a box is two columns and two rows. The first column is chosen, then the second is chosen
*knowing the first* and only at or to the right of it (the same for rows: top, then bottom). So the brain
learns "left edge" and "right edge" as different jobs, and its top choice is a real box. (With two independent,
interchangeable picks, torch-01 learned "an edge, either one" for both: sampling them in training usually gave
a full-width stroke and scored 0.58, but taking each pick's top choice put both on the same edge, a 2 x 2 dot,
and scored 0.06.) The action meaning is unchanged (the environment sorts the pair anyway), so brains still
drop into the Unity scene.

Choices, in order: shape (3), paint (8), column a (18), column b (18, >= a), row a (32), row b (32, >= a).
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
    """Picks two edges along one axis: the first anywhere, the second at or after the first, seeing where it is."""

    def __init__(self, ch, hidden):
        super().__init__()
        self.g = nn.Linear(hidden, 2 * ch)
        self.c1 = nn.Conv1d(2 * ch, ch, 3, padding=1)
        self.first = nn.Conv1d(ch, 1, 1)
        self.c2 = nn.Conv1d(ch + 2, ch, 3, padding=1)
        self.second = nn.Conv1d(ch, 1, 1)

    def features(self, line, g):             # line: (B, 2ch, L) mean+max pooled features; g: (B, hidden)
        x = F.relu(line + self.g(g).unsqueeze(2))
        return F.relu(self.c1(x))            # (B, ch, L)

    def logits_first(self, h):
        return self.first(h).squeeze(1)      # (B, L)

    def logits_second(self, h, a):
        """Scores for the second edge, given the first edge a (B,): each line also sees its distance from a."""
        L = h.shape[2]
        pos = torch.arange(L, device=h.device).unsqueeze(0)
        rel = ((pos - a.unsqueeze(1)).float() / L).unsqueeze(1).to(h.dtype)
        at = (pos == a.unsqueeze(1)).float().unsqueeze(1).to(h.dtype)
        x = F.relu(self.c2(torch.cat([h, rel, at], 1)))
        return self.second(x).squeeze(1)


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
        """Returns (shape logits, paint logits, column features, row features, value)."""
        x = F.relu(self.stem(pic))
        grid = F.relu(self.res(self.down(x)))                             # (B, ch, 32, 18)
        s = F.relu(self.squeeze(grid)).flatten(1)
        g = self.mix(torch.cat([F.relu(self.img(s)), F.relu(self.vec(vec))], 1))
        col_h = self.cols.features(torch.cat([grid.mean(2), grid.amax(2)], 1), g)   # (B, ch, 18)
        row_h = self.rows.features(torch.cat([grid.mean(3), grid.amax(3)], 1), g)   # (B, ch, 32)
        return self.shape(g), self.slot(g), col_h, row_h, self.value(g).squeeze(1)


def split(x):
    """(B, 111) -> list of the 6 branches."""
    return list(torch.split(x, R.BRANCHES, dim=1))


def act(net, out, mask, deterministic=False, acts=None):
    """Makes the six choices in order (or, given acts, scores them). out: net(pic, vec); mask: (B, 111) with
    1 = allowed. Returns actions (B, 6) long, total log-probability (B,) and total entropy (B,), in float32."""
    shape_l, slot_l, col_h, row_h, _ = out
    ms = split(mask)
    chosen = []
    logp = torch.zeros(mask.shape[0], device=mask.device)
    ent = torch.zeros(mask.shape[0], device=mask.device)

    def pick(logits, m, i):
        nonlocal logp, ent
        lp = F.log_softmax(logits.float().masked_fill(m < 0.5, -1e8), 1)
        if acts is not None:
            a = acts[:, i]
        elif deterministic:
            a = lp.argmax(1)
        else:
            a = torch.distributions.Categorical(logits=lp).sample()
        logp = logp + lp.gather(1, a.unsqueeze(1)).squeeze(1)
        ent = ent - (lp.exp() * lp).sum(1)
        chosen.append(a)
        return a

    pick(shape_l, ms[0], 0)
    pick(slot_l, ms[1], 1)
    for k, (head, h) in enumerate(((net.cols, col_h), (net.rows, row_h))):
        i = 2 + 2 * k
        a = pick(head.logits_first(h), ms[i], i)
        L = h.shape[2]
        after = (torch.arange(L, device=h.device).unsqueeze(0) >= a.unsqueeze(1)).to(ms[i + 1].dtype)
        pick(head.logits_second(h, a), ms[i + 1] * after, i + 1)
    return torch.stack(chosen, 1), logp, ent


class MLAgentsExport(nn.Module):
    """Wraps the net in ML-Agents' ONNX interface (inputs obs_0, obs_1, action_masks; outputs version_number,
    memory_size, discrete_actions, discrete_action_output_shape, deterministic_discrete_actions), so the file
    drops into the Unity scene's Model field and runs in sim/painter/painter_brain.py. Both action outputs are
    the top choices, made in order like in training: a painting is meant to be watched, not sampled."""

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.version_number = nn.Parameter(torch.tensor([3.0]), requires_grad=False)
        self.memory_size = nn.Parameter(torch.tensor([0.0]), requires_grad=False)
        self.discrete_shape = nn.Parameter(torch.tensor([[float(n) for n in R.BRANCHES]]), requires_grad=False)

    def forward(self, obs_0, obs_1, action_masks):
        a, _, _ = act(self.net, self.net(obs_0, obs_1), action_masks, deterministic=True)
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
