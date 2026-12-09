"""
Paints with a trained brain and draws a contact sheet: each row is a target, then the brain's paintings at
several stroke budgets. Works with this repo's brains (.onnx or .pt) and with ML-Agents brains from
unity_ml-agents_exhibits (dip-then-paint ones, painter-05 on), since they share the same interface.

    python play.py runs/torch-01/Painter-20000000.onnx --complexity 1 --out sheet.png
    python play.py brain.onnx --complexity 0.5 --rows 6 --budgets 3 6 12 24 48 96 --palette

Prints the average score at each budget (over --scenes paintings, default 40).
"""
import argparse

import numpy as np

from painter import rules as R

SAMPLE = False  # --sample: pick actions at random by the brain's odds (as in training) instead of the top choice


class OnnxBrain:
    def __init__(self, path):
        import onnxruntime as ort
        self.s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        vec = [i for i in self.s.get_inputs() if i.name == "obs_1"][0]
        if vec.shape[1] != R.VEC_SIZE:
            raise SystemExit(f"{path} takes {vec.shape[1]} numbers; dip-then-paint brains take {R.VEC_SIZE}")

    def act(self, pic, vec, mask):
        out = "discrete_actions" if SAMPLE else "deterministic_discrete_actions"
        return self.s.run([out], {"obs_0": pic[None], "obs_1": vec[None], "action_masks": mask[None]})[0][0]


class TorchBrain:
    def __init__(self, path):
        import torch
        from painter.model import PainterNet, act
        blob = torch.load(path, map_location="cpu")
        cfg = blob.get("config", {})
        self.net = PainterNet(cfg.get("channels", 64), cfg.get("hidden", 512))
        self.net.load_state_dict(blob["net"])
        self.net.eval()
        self.torch, self.policy = torch, act

    def act(self, pic, vec, mask):
        t = self.torch
        with t.no_grad():
            out = self.net(t.from_numpy(pic)[None], t.from_numpy(vec)[None])
            a, _, _ = self.policy(self.net, out, t.from_numpy(mask)[None], deterministic=not SAMPLE)
        return a[0].numpy()


def load(path):
    return TorchBrain(path) if path.endswith(".pt") else OnnxBrain(path)


def paint(brain, target, c, budget):
    """One painting, dip then paint each stroke, exactly as the environment runs it. Returns (canvas, score)."""
    canvas = np.full_like(target, R.UNPAINTED)
    w = R.weights(target)
    brush = -1
    for left in range(budget, 0, -1):
        for painting in (False, True):
            pic = R.picture(canvas, target)
            vec = R.vector(canvas, target, left, budget, c, painting, brush)
            mask = R.action_mask(canvas, target, painting, brush)
            a = brain.act(pic, vec, mask)
            if not painting:
                brush = int(a[1])
            else:
                R.apply_stroke(canvas, target, w, a, brush)
    return canvas, R.score(canvas, target, w)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("brain")
    ap.add_argument("--complexity", type=float, default=1.0)
    ap.add_argument("--budgets", type=int, nargs="+", default=[4, 8, 16, 32, 64])
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--scenes", type=int, default=40)
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--out", default="sheet.png")
    ap.add_argument("--sample", action="store_true",
                    help="sample choices by the brain's odds, as training does (.pt brains, and .onnx brains "
                         "whose discrete_actions output samples; this repo's .onnx always takes the top choice)")
    args = ap.parse_args()
    global SAMPLE
    SAMPLE = args.sample

    brain = load(args.brain)
    rng = np.random.default_rng(args.seed)
    scores = {b: [] for b in args.budgets}
    rows = []
    for i in range(max(args.rows, args.scenes)):
        target = R.render(R.scene(args.complexity, rng))
        pal = R.palette(rng)
        pics = [target]
        for b in args.budgets:
            cv, sc = paint(brain, target, args.complexity, b)
            scores[b].append(sc)
            pics.append(cv)
        if i < args.rows:
            rows.append([R.to_rgb(p, pal) for p in pics])
    for b in args.budgets:
        print(f"{b:3d} strokes: {np.mean(scores[b]):.3f}")

    from PIL import Image
    s, gap = args.scale, 6
    tw, th = R.W * s, R.H * s
    img = Image.new("RGB", (len(rows[0]) * (tw + gap) + gap, len(rows) * (th + gap) + gap), (40, 40, 44))
    for r, row in enumerate(rows):
        for c, a in enumerate(row):
            im = Image.fromarray((a * 255).astype(np.uint8)).resize((tw, th), Image.NEAREST)
            img.paste(im, (gap + c * (tw + gap), gap + r * (th + gap)))
    img.save(args.out)
    print("wrote", args.out, "(columns: target, then", ", ".join(map(str, args.budgets)), "strokes)")


if __name__ == "__main__":
    main()
