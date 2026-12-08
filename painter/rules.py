"""
Painter's rules, in plain numpy: the scene generator, the brush, the reward, the observations and the action
masks. This is the reference: painter/env.py is the same rules batched on the GPU, and check_env.py proves
they agree. It is also a copy of sim/painter/painter_core.py in unity_ml-agents_exhibits, which matches the
Unity version (PainterScenes.cs, PainterAgent.cs), so brains move freely between the two setups.

The canvas is 36 x 64 (9:16, a phone wallpaper). Everything works in palette *slots*, not colours:
a scene is a stack of shapes, each painted with one of 8 slots, and the agent paints with slots too.
Colours only arrive when a page draws the result, so any palette can be swapped in afterwards.

Coordinates: u across (0 left .. 1 right), v down (0 top .. 1 bottom). A pixel is painted when its
centre ((x + 0.5) / W, (y + 0.5) / H) is inside the shape.
"""
import numpy as np

W, H = 36, 64
SLOTS = 8
UNPAINTED = -1
ASPECT = W / H  # a circle's height in v is its width in u times this

# Slots (what the generator uses each one for; the agent doesn't know or care)
SKY, GLOW, SUN, PEAKS, HILLS, GROUND, LEAVES, DARK = range(8)

RECT, ELLIPSE, TRIANGLE = range(3)
SHAPE_NAMES = ["rect", "ellipse", "triangle"]

_cu = (np.arange(W) + 0.5) / W
_cv = (np.arange(H) + 0.5) / H
CU, CV = np.meshgrid(_cu, _cv)  # H x W


def mask(shape, u0, v0, u1, v1):
    """Pixels covered by a shape in the box (u0, v0)-(u1, v1). Triangles point up (apex at the top middle)."""
    if shape == RECT:
        return (CU >= u0) & (CU < u1) & (CV >= v0) & (CV < v1)
    mx, my = (u0 + u1) * 0.5, (v0 + v1) * 0.5
    rx, ry = max(1e-6, (u1 - u0) * 0.5), max(1e-6, (v1 - v0) * 0.5)
    if shape == ELLIPSE:
        return ((CU - mx) / rx) ** 2 + ((CV - my) / ry) ** 2 <= 1.0
    t = (CV - v0) / max(1e-6, v1 - v0)  # 0 at the apex, 1 at the base
    return (t >= 0) & (t < 1) & (np.abs(CU - mx) <= rx * t)


def paint(img, stroke):
    shape, slot, u0, v0, u1, v1 = stroke
    img[mask(shape, u0, v0, u1, v1)] = slot


GX, GY = 18, 32  # the brush's grid: box edges snap to every 2 pixels


def box_from_action(l, r, t, b):
    """4 discrete actions to a box on the 2-pixel grid: two column picks (0..17) and two row picks (0..31),
    in any order. The box runs from the smaller pick's cell to the larger pick's cell, inclusive, so it's
    always at least one cell (2 x 2 pixels)."""
    u0, u1 = min(l, r) / GX, (max(l, r) + 1) / GX
    v0, v1 = min(t, b) / GY, (max(t, b) + 1) / GY
    return u0, v0, u1, v1


def action_from_box(u0, v0, u1, v1):
    """The grid picks nearest a box (for the autopilot): edges rounded to the nearest grid line."""
    l = int(np.clip(round(u0 * GX), 0, GX - 1)); r = int(np.clip(round(u1 * GX) - 1, l, GX - 1))
    t = int(np.clip(round(v0 * GY), 0, GY - 1)); b = int(np.clip(round(v1 * GY) - 1, t, GY - 1))
    return l, r, t, b


def needed(canvas, target):
    """Slots some pixel still needs (target uses it there and the canvas doesn't have it yet). The agent's
    slot choices are masked to these, so a paint it's finished with is put away."""
    m = np.zeros(SLOTS, bool)
    wrong = canvas != target
    for s in np.unique(target[wrong]):
        m[s] = True
    return m


def profiles(canvas, target):
    """The agent's 800 'still needed' numbers: for each slot, per row (64) then per column (36), the fraction of
    that row's / column's pixels where the target has the slot and the canvas doesn't yet. Boxes are
    axis-aligned, so these line up one-to-one with the row and column picks. Slot-major: [slot][rows, cols].
    Must match PainterAgent.CollectObservations."""
    out = []
    wrong = canvas != target
    for k in range(SLOTS):
        m = wrong & (target == k)
        out.append(m.sum(axis=1) / W)   # rows
        out.append(m.sum(axis=0) / H)   # columns
    return np.concatenate(out)


# ---------------------------------------------------------------- scenes

def scene(c, rng):
    """A landscape as a list of strokes (shape, slot, u0, v0, u1, v1), back to front.
    c (0..1, the curriculum's 'complexity') adds layers and more of each thing:
      0     sky and ground, maybe one sun
      0.25  + horizon glow band, sun, a cloud
      0.5   + far mountains
      0.75  + rolling hills, a lake
      1     + trees and houses, more clouds
    """
    s = []
    hz = rng.uniform(0.5, 0.72)                      # horizon
    s.append((RECT, SKY, 0.0, 0.0, 1.0, 1.0))
    if c >= 0.2:
        s.append((RECT, GLOW, 0.0, hz - rng.uniform(0.06, 0.16), 1.0, hz))
    sun_p = 0.35 if c < 0.2 else 1.0
    if rng.random() < sun_p:
        r = rng.uniform(0.07, 0.16)
        cx, cy = rng.uniform(0.15, 0.85), rng.uniform(0.12, hz - 0.1)
        s.append((ELLIPSE, SUN, cx - r, cy - r * ASPECT, cx + r, cy + r * ASPECT))
    if c >= 0.2:
        for _ in range(rng.integers(1, 2 + int(c * 3))):   # clouds: 1 at 0.25, up to 3 at 1
            cw, ch = rng.uniform(0.18, 0.4), rng.uniform(0.025, 0.05)
            cx, cy = rng.uniform(0.0, 1.0), rng.uniform(0.06, hz - 0.2)
            s.append((ELLIPSE, GLOW, cx - cw / 2, cy - ch / 2, cx + cw / 2, cy + ch / 2))
    if c >= 0.45:
        n = rng.integers(1, 2 + int((c - 0.45) * 5))          # 1-2 at 0.5, up to 3-4 at 1
        for _ in range(n):
            w, h = rng.uniform(0.35, 0.9), rng.uniform(0.1, 0.24)
            cx = rng.uniform(0.0, 1.0)
            s.append((TRIANGLE, PEAKS, cx - w / 2, hz - h, cx + w / 2, hz + 0.002))
    if c >= 0.7:
        for _ in range(rng.integers(1, 3)):
            w, h = rng.uniform(0.6, 1.4), rng.uniform(0.06, 0.12)
            cx = rng.uniform(0.0, 1.0)
            s.append((ELLIPSE, HILLS, cx - w / 2, hz - h, cx + w / 2, hz + h))
    s.append((RECT, GROUND, 0.0, hz, 1.0, 1.0))
    if c >= 0.7 and rng.random() < 0.6:                      # a lake
        lw, lh = rng.uniform(0.4, 0.9), rng.uniform(0.05, 0.1)
        lx, ly = rng.uniform(0.2, 0.8), rng.uniform(hz + 0.08, 0.9)
        s.append((ELLIPSE, GLOW, lx - lw / 2, ly - lh / 2, lx + lw / 2, ly + lh / 2))
    if c >= 0.9:
        things = rng.integers(2, 6)
        for _ in range(things):
            base = rng.uniform(hz + 0.04, 0.97)              # further down = nearer = bigger
            k = 0.6 + (base - hz) / (1 - hz) * 1.2
            x = rng.uniform(0.08, 0.92)
            if rng.random() < 0.3:                           # a house: wall + roof
                w, h = 0.13 * k, 0.05 * k
                s.append((RECT, DARK, x - w / 2, base - h, x + w / 2, base))
                s.append((TRIANGLE, PEAKS, x - w * 0.62, base - h - 0.05 * k, x + w * 0.62, base - h))
            elif rng.random() < 0.5:                         # a pine: trunk + cone
                w, h = 0.1 * k, 0.11 * k
                s.append((RECT, DARK, x - 0.012 * k, base - 0.03 * k, x + 0.012 * k, base))
                s.append((TRIANGLE, LEAVES, x - w / 2, base - 0.03 * k - h, x + w / 2, base - 0.02 * k))
            else:                                            # a round tree: trunk + blob
                r = 0.06 * k
                s.append((RECT, DARK, x - 0.013 * k, base - 0.05 * k, x + 0.013 * k, base))
                s.append((ELLIPSE, LEAVES, x - r, base - 0.05 * k - r * ASPECT * 1.6,
                          x + r, base - 0.04 * k))
    return s


def render(strokes):
    img = np.full((H, W), UNPAINTED, dtype=np.int8)
    for st in strokes:
        paint(img, st)
    return img


MIN_BUDGET, MAX_BUDGET = 3, 96


def budget(c):
    """The lesson's typical strokes per painting. Must match PainterScenes.Budget."""
    return int(round(8 + 40 * c))


def sample_budget(c, rng):
    """Training varies the budget so the brain copes with whatever a visitor's slider sets: 0.35x to 2x the
    lesson's typical budget, spread evenly in log space (as many short paintings as long ones).
    Must match PainterScenes.SampleBudget."""
    k = np.exp(rng.uniform(np.log(0.35), np.log(2.0)))
    return int(np.clip(round(budget(c) * k), MIN_BUDGET, MAX_BUDGET))


# ---------------------------------------------------------------- reward

def weights(target):
    """Per-pixel worth: half shared evenly by all pixels, half shared evenly by the slots in the picture,
    so a 6-pixel sun is worth as much as the whole sky's slot share. Sums to 1."""
    n = target.size
    slots, counts = np.unique(target, return_counts=True)
    w = np.full(target.shape, 0.5 / n)
    for s, k in zip(slots, counts):
        w[target == s] += 0.5 / (len(slots) * k)
    return w


def score(canvas, target, w):
    return float(w[canvas == target].sum())


# ---------------------------------------------------------------- painters (for calibrating)

def replay(strokes, budget_):
    """Cheats completely: paints the generator's own strokes. Perfect if the budget allows."""
    return strokes[:budget_]


def greedy(target, budget_, rng, tries=300):
    """Cheats a little: tries `tries` random strokes each turn, scores each against the target, keeps the best.
    Candidates are seeded from the target (a box around a random wrong pixel, grown to fit its slot's
    region), so it's a fair stand-in for a painter that can see well but doesn't plan."""
    w = weights(target)
    canvas = np.full_like(target, UNPAINTED)
    cur = score(canvas, target, w)
    out = []
    slots_in = np.unique(target)
    for _ in range(budget_):
        wrong = np.argwhere(canvas != target)
        if len(wrong) == 0:
            break
        best, best_s = None, cur
        for _t in range(tries):
            y, x = wrong[rng.integers(len(wrong))]
            slot = int(target[y, x]) if rng.random() < 0.85 else int(rng.choice(slots_in))  # target[y, x] is always needed
            m = target == slot
            ys, xs = np.nonzero(m)
            # a box between the clicked pixel and the slot's extent, jittered
            u0 = (min(x, rng.choice(xs)) + rng.uniform(-1, 1)) / W
            u1 = (max(x, rng.choice(xs)) + 1 + rng.uniform(-1, 1)) / W
            v0 = (min(y, rng.choice(ys)) + rng.uniform(-1, 1)) / H
            v1 = (max(y, rng.choice(ys)) + 1 + rng.uniform(-1, 1)) / H
            if rng.random() < 0.3:
                u0, u1, v0, v1 = xs.min() / W, (xs.max() + 1) / W, ys.min() / H, (ys.max() + 1) / H
            shape = int(rng.integers(3))
            u0, v0, u1, v1 = box_from_action(*action_from_box(min(u0, u1), min(v0, v1), max(u0, u1), max(v0, v1)))
            st = (shape, slot, u0, v0, u1, v1)
            trial = canvas.copy()
            paint(trial, st)
            s = score(trial, target, w)
            if s > best_s:
                best, best_s = st, s
        if best is None:
            break
        paint(canvas, best)
        out.append(best)
        cur = best_s
    return out, canvas


# ---------------------------------------------------------------- palettes (display only)

def hsv(h, s, v):
    h = (h % 1.0) * 6; i = int(h); f = h - i
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    return [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)][i % 6]


def palette(rng):
    """8 colours for the 8 slots, in a loose 'illustrated landscape' harmony. Display only."""
    h = rng.random()
    dusk = rng.random() < 0.35
    sky = hsv(h, 0.35 + 0.2 * dusk, 0.55 if dusk else 0.9)
    glow = hsv(h + 0.08, 0.3, 0.97 if not dusk else 0.8)
    sun = hsv(h + 0.45 + rng.uniform(-0.1, 0.1), 0.55, 1.0)
    peaks = hsv(h + 0.6, 0.25, 0.45 if dusk else 0.62)
    hills = hsv(h + 0.75, 0.4, 0.42 if dusk else 0.58)
    ground = hsv(h + 0.85, 0.45, 0.32 if dusk else 0.5)
    leaves = hsv(h + 0.9, 0.55, 0.22 if dusk else 0.33)
    dark = hsv(h + 0.55, 0.3, 0.14)
    return np.array([sky, glow, sun, peaks, hills, ground, leaves, dark])


def to_rgb(img, pal, unpainted=(0.96, 0.95, 0.92)):
    out = np.empty(img.shape + (3,))
    out[:] = unpainted
    for s in range(SLOTS):
        out[img == s] = pal[s]
    return out


# ---------------------------------------------------------------- the agent's view and choices
# (same layout as PainterSensor.cs / PainterAgent.cs, so ML-Agents and torch brains are interchangeable)

BRANCHES = [3, SLOTS, GX, GX, GY, GY]   # shape, slot, column, column, row, row
MASK_SIZE = sum(BRANCHES)               # 111
PIC_CHANNELS = 2 * SLOTS + 1            # 17
VEC_SIZE = 5 + SLOTS + SLOTS * (H + W)  # 813
IDLE_COST = 0.01                        # a stroke that changes nothing while work is left
LESSONS = [("Blocks", 0.0, 0.85), ("Glow", 0.25, 0.78), ("Peaks", 0.5, 0.86), ("Hills", 0.75, 0.83),
           ("Village", 1.0, None)]       # name, complexity, reward to move on


def picture(canvas, target):
    """The 17 x 64 x 36 picture: target slots one-hot (8), canvas slots one-hot (8), still wrong (1)."""
    o = np.zeros((PIC_CHANNELS, H, W), np.float32)
    for k in range(SLOTS):
        o[k] = target == k
        o[SLOTS + k] = canvas == k
    o[2 * SLOTS] = canvas != target
    return o


def vector(canvas, target, left, budget_, c, painting, brush):
    """The 813 numbers: strokes left / budget, strokes left / 96, budget / 96, complexity, phase (1 = paint),
    brush paint one-hot (8; all 0 before the first dip), then the still-needed profiles."""
    head = [left / budget_, left / MAX_BUDGET, budget_ / MAX_BUDGET, c, 1.0 if painting else 0.0]
    b = np.zeros(SLOTS)
    if brush >= 0:
        b[brush] = 1
    return np.concatenate([head, b, profiles(canvas, target)]).astype(np.float32)


def action_mask(canvas, target, painting, brush):
    """111 ones and zeros (1 = allowed). Dip: paints still needed (or any of the target's when the canvas is
    perfect), everything else pinned to 0. Paint: the brush's paint; shape and box free."""
    if painting:
        slots = np.zeros(SLOTS); slots[brush] = 1
        return np.concatenate([np.ones(3), slots, np.ones(2 * GX + 2 * GY)]).astype(np.float32)
    need = needed(canvas, target)
    if not need.any():
        need = np.zeros(SLOTS, bool); need[np.unique(target)] = True
    pin = lambda n: np.r_[1.0, np.zeros(n - 1)]
    return np.concatenate([pin(3), need, pin(GX), pin(GX), pin(GY), pin(GY)]).astype(np.float32)


def apply_stroke(canvas, target, w, action, brush):
    """Paints one stroke in place and returns (reward, changed). Matches PainterAgent.OnActionReceived."""
    work_left = bool((canvas != target).any())
    u0, v0, u1, v1 = box_from_action(action[2], action[3], action[4], action[5])
    m = mask(int(action[0]), u0, v0, u1, v1)
    before = score(canvas, target, w)
    changed = bool((m & (canvas != brush)).any())
    canvas[m] = brush
    r = score(canvas, target, w) - before
    if not changed and work_left:
        r -= IDLE_COST
    return r, changed


def scene_bank(c, n, seed=0):
    """n rendered targets for complexity c, as an int8 array (n, H, W)."""
    rng = np.random.default_rng(seed)
    out = np.empty((n, H, W), np.int8)
    for i in range(n):
        out[i] = render(scene(c, rng))
    return out
