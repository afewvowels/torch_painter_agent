"""
Proves the GPU environment (painter/env.py) follows the reference rules (painter/rules.py) exactly: random legal
actions go to both, and every canvas, reward, observation, mask and episode end has to match. Then it times
the environment on its own and the full network step.

    python check_env.py            # on the GPU if there is one
    python check_env.py --device cpu
"""
import argparse
import time

import numpy as np
import torch

from painter import rules as R
from painter.env import PainterEnv
from painter.model import PainterNet, act, export_onnx


def mirror_reset(env, i):
    t = env.target[i].cpu().numpy().astype(np.int8)
    return dict(target=t, canvas=np.full_like(t, R.UNPAINTED), w=R.weights(t),
                left=int(env.budget[i]), budget=int(env.budget[i]), c=float(env.comp[i]), brush=-1)


def check(dev, n=48, decisions=400, complexity=1.0):
    env = PainterEnv(n, dev, complexity, bank_size=500, seed=3)
    ref = [mirror_reset(env, i) for i in range(n)]
    rng = np.random.default_rng(0)
    worst = dict(reward=0.0, vec=0.0)
    episodes = 0
    for step in range(decisions):
        painting = env.painting
        pic, vec, mask = (x.cpu().numpy() for x in env.obs())
        acts = np.zeros((n, 6), np.int64)
        for i, m in enumerate(ref):
            # observations and masks must match the reference
            rp = R.picture(m["canvas"], m["target"])
            rv = R.vector(m["canvas"], m["target"], m["left"], m["budget"], m["c"], painting, m["brush"])
            rm = R.action_mask(m["canvas"], m["target"], painting, m["brush"])
            assert np.array_equal(pic[i], rp), f"picture differs (env {i}, decision {step})"
            gap = float(np.abs(vec[i] - rv).max())
            worst["vec"] = max(worst["vec"], gap)
            assert gap < 1e-5, f"vector differs by {gap} (env {i}, decision {step})"
            assert np.array_equal(mask[i], rm), f"mask differs (env {i}, decision {step}): {mask[i]} vs {rm}"
            # a random legal action, mostly with big boxes so strokes do something
            off = 0
            for b, size in enumerate(R.BRANCHES):
                legal = np.nonzero(rm[off:off + size])[0]
                acts[i, b] = rng.choice(legal)
                off += size
        r, d, info = env.step(torch.from_numpy(acts).to(dev))
        r, d = r.cpu().numpy(), d.cpu().numpy()
        for i, m in enumerate(ref):
            if not painting:
                m["brush"] = int(acts[i, 1])
                assert r[i] == 0 and not d[i]
                continue
            rr, _ = R.apply_stroke(m["canvas"], m["target"], m["w"], acts[i], m["brush"])
            worst["reward"] = max(worst["reward"], abs(float(r[i]) - rr))
            assert abs(float(r[i]) - rr) < 1e-4, f"reward differs (env {i}, decision {step}): {r[i]} vs {rr}"
            m["left"] -= 1
            assert bool(d[i]) == (m["left"] <= 0), f"episode end differs (env {i})"
            if d[i]:
                episodes += 1
                ref[i] = mirror_reset(env, i)          # the env already started its next painting
            else:
                ec = env.canvas[i].cpu().numpy()
                bad = np.argwhere(ec != m["canvas"])
                assert len(bad) == 0, (f"canvas differs (env {i}, decision {step}): {len(bad)} pixels, first at "
                                       f"row/col {bad[0].tolist()}; stroke {acts[i].tolist()} "
                                       f"(shape, paint, col, col, row, row)")
    print(f"rules match: {decisions} decisions x {n} canvases, {episodes} paintings finished, "
          f"largest reward gap {worst['reward']:.2e}, largest vector gap {worst['vec']:.2e}")


def speed(dev, n):
    env = PainterEnv(n, dev, 1.0, bank_size=5000, seed=1)
    net = PainterNet().to(dev).eval()
    sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    acts = None
    for label, with_net in (("environment only", False), ("environment + network", True)):
        steps = 0
        sync(); t = time.time()
        with torch.no_grad():
            while time.time() - t < 5:
                pic, vec, mask = env.obs()
                if with_net or acts is None:
                    acts, _, _ = act(net, net(pic, vec), mask)
                else:  # reuse legal-ish actions: pick the first allowed paint on dips
                    acts = acts.clone()
                    acts[:, 1] = mask[:, 3:11].argmax(1)
                env.step(acts)
                steps += n
        sync()
        print(f"{label:24s} {steps / (time.time() - t):>10,.0f} decisions/s with {n} canvases")


def export_check(dev):
    """Exports an untrained brain to ONNX and checks onnxruntime makes the same top choices as PyTorch
    on real observations (including the edges-in-order logic), so .onnx files behave like training."""
    import os, tempfile
    import onnxruntime as ort
    torch.manual_seed(5)
    net = PainterNet().to(dev).eval()
    env = PainterEnv(64, dev, 1.0, bank_size=500, seed=9)
    path = os.path.join(tempfile.mkdtemp(), "check.onnx")
    export_onnx(net, path)
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    mismatches = total = 0
    with torch.no_grad():
        for _ in range(12):
            pic, vec, mask = env.obs()
            a, _, _ = act(net, net(pic, vec), mask, deterministic=True)
            o = sess.run(["deterministic_discrete_actions"], {"obs_0": pic.cpu().numpy(), "obs_1": vec.cpu().numpy(),
                                                              "action_masks": mask.cpu().numpy()})[0]
            mismatches += int((torch.from_numpy(o) != a.cpu()).any(1).sum())
            total += len(a)
            assert (a[:, 3] >= a[:, 2]).all() and (a[:, 5] >= a[:, 4]).all(), "second edge before the first"
            env.step(a)
    # float32 on CPU vs GPU can flip a near-tie now and then; more than a few percent means a real difference
    print(f"onnx export: top choices match PyTorch on {total - mismatches}/{total} observations")
    assert mismatches <= total * 0.05, "the exported brain chooses differently from PyTorch"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--envs", type=int, default=2048)
    args = ap.parse_args()
    dev = torch.device(args.device)
    for c in (0.0, 0.5, 1.0):
        check(dev, complexity=c)
    export_check(dev)
    speed(dev, args.envs)


if __name__ == "__main__":
    main()
