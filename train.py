"""
Trains the Painter with PPO, entirely on the GPU: no Unity, no ML-Agents.

    python train.py --run-id torch-02                 # new run
    python train.py --run-id torch-02 --resume        # carry on (same lesson, optimizer and step count)
    python train.py --run-id smoke --envs 64 --max-steps 200000 --bank 2000   # quick test

Writes to runs/<run-id>/: TensorBoard logs (same tag names as ML-Agents, so the two setups chart side by
side: `tensorboard --logdir runs`), checkpoint.pt (for --resume), and Painter-<step>.pt / .onnx snapshots.
The .onnx files use ML-Agents' interface, so they drop into the Unity scene's Model field and run in
sim/painter/painter_brain.py (unity_ml-agents_exhibits) or play.py here.

"Steps" are decisions, like ML-Agents counts them: each stroke is two (dip, then paint).
"""
import argparse
import collections
import dataclasses
import json
import math
import os
import time

import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from painter import rules as R
from painter.env import PainterEnv, make_obs
from painter.model import PainterNet, act, export_onnx


@dataclasses.dataclass
class Config:
    run_id: str = "torch-02"
    envs: int = 2048              # canvases painted at once
    horizon: int = 64             # decisions per canvas per rollout (rollout = envs x horizon decisions)
    epochs: int = 3
    minibatch: int = 2048
    lr: float = 3e-4              # linear decay to 0 over max_steps
    gamma: float = 0.975          # two decisions a stroke: ~0.95 a stroke
    lam: float = 0.95
    clip: float = 0.2
    entropy: float = 0.01         # ML-Agents' beta
    value_coef: float = 0.5
    max_grad: float = 0.5
    max_steps: int = 60_000_000
    checkpoint_every: int = 2_000_000
    lesson_window: int = 2000     # episodes averaged for the curriculum
    lesson_min: int = 2000        # episodes in a lesson before it can move on
    bank: int = 50_000            # scenes kept on the GPU per lesson
    bank_refresh: int = 1000      # scenes replaced each rollout
    channels: int = 64
    hidden: int = 512
    seed: int = 0
    start_lesson: int = 0
    budget: int = 0               # fixed strokes per painting (0 = sample like the Unity version)
    amp: int = 1                  # 1 = run the network in bfloat16 on the GPU's tensor cores (much faster), 0 = float32


def lr_at(cfg, step):
    return cfg.lr * max(0.0, 1.0 - step / cfg.max_steps)


def main():
    cfg = Config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in dataclasses.fields(Config):
        ap.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    out = os.path.join("runs", args.run_id or cfg.run_id)
    ckpt_path = os.path.join(out, "checkpoint.pt")
    state = None
    if args.resume:
        state = torch.load(ckpt_path, map_location="cpu")
        cfg = Config(**state["config"])
    for f in dataclasses.fields(Config):
        v = getattr(args, f.name)
        if v is not None:
            setattr(cfg, f.name, v)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.json"), "w") as fh:
        json.dump(dataclasses.asdict(cfg), fh, indent=2)

    dev = torch.device(args.device)
    torch.manual_seed(cfg.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    net = PainterNet(cfg.channels, cfg.hidden).to(dev).to(memory_format=torch.channels_last)
    amp = bool(cfg.amp) and dev.type == "cuda"

    def policy(pic, vec, mask, deterministic=False, acts=None):
        """The network and its choices (or the score of given choices), under bfloat16 autocast when amp is on.
        Returns actions, log-probability, entropy and value, all float32 / long."""
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
            out = net(pic.contiguous(memory_format=torch.channels_last), vec)
            a, lp, ent = act(net, out, mask, deterministic, acts)
        return a, lp.float(), ent.float(), out[4].float()
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    step, lesson = 0, cfg.start_lesson
    if state:
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        step, lesson = state["step"], state["lesson"]
    print(f"{out}: {sum(p.numel() for p in net.parameters()):,} parameters on {dev}"
          f"{' (bfloat16)' if amp else ''}, step {step:,}, lesson {R.LESSONS[lesson][0]}")

    t0 = time.time()
    env = PainterEnv(cfg.envs, dev, R.LESSONS[lesson][1], cfg.bank, cfg.seed + step, cfg.budget)
    print(f"scene bank ready in {time.time() - t0:.1f}s")
    writer = SummaryWriter(out)
    window = collections.deque(maxlen=cfg.lesson_window)
    in_lesson = 0
    ep_ret = torch.zeros(cfg.envs, device=dev)
    next_ckpt = (step // cfg.checkpoint_every + 1) * cfg.checkpoint_every

    def evaluate_greedy(n=256):
        """Paints n scenes of the current lesson taking the top choice every time (as play.py, Unity and the
        web page do) and returns the average score. Training samples its choices, so this can lag behind."""
        net.eval()
        ev = PainterEnv(n, dev, env.complexity, max(2000, n * 4), cfg.seed + 7 + step)
        done = torch.zeros(n, dtype=torch.bool, device=dev)
        total = torch.zeros(n, device=dev)
        with torch.no_grad():
            for _ in range(2 * R.MAX_BUDGET):
                pic, vec, mask = ev.obs()
                a, _, _, _ = policy(pic, vec, mask, deterministic=True)
                _, d, info = ev.step(a)
                if info is not None:
                    fin = d.nonzero().squeeze(1)
                    first = ~done[fin]
                    total[fin[first]] = info["score"][first]
                    done[fin] = True
                if done.all():
                    break
        net.train()
        return total[done].mean().item()

    def save(snapshot):
        blob = dict(net=net.state_dict(), opt=opt.state_dict(), step=step, lesson=lesson,
                    config=dataclasses.asdict(cfg))
        torch.save(blob, ckpt_path)
        if snapshot:
            torch.save(blob, os.path.join(out, f"Painter-{step}.pt"))
            export_onnx(net, os.path.join(out, f"Painter-{step}.onnx"))
            net.train()

    T, N = cfg.horizon, cfg.envs
    while step < cfg.max_steps:
        it0 = time.time()
        # ---------------------------------------------------------------- rollout
        keys = ("target", "canvas", "left", "budget", "comp", "brush", "painting")
        buf = {k: [] for k in keys}
        acts, logps, vals, rews, dones = [], [], [], [], []
        stats = collections.defaultdict(list)
        net.eval()
        with torch.no_grad():
            for _ in range(T):
                st = env.state()
                pic, vec, mask = env.obs()
                a, lp, _, v = policy(pic, vec, mask)
                r, d, info = env.step(a)
                for k in keys:
                    buf[k].append(st[k])
                acts.append(a); logps.append(lp); vals.append(v); rews.append(r); dones.append(d)
                ep_ret += r
                if info is not None:
                    fin = d.nonzero().squeeze(1)
                    stats["return"].append(ep_ret[fin].clone())
                    for k, val in info.items():
                        stats[k].append(val)
                    ep_ret[fin] = 0
            pic, vec, mask = env.obs()
            _, _, _, last_v = policy(pic, vec, mask)

        # GAE: a done step ends its painting, so nothing flows back across it
        rews, dones, vals = torch.stack(rews), torch.stack(dones).float(), torch.stack(vals)
        adv = torch.zeros_like(rews)
        gae = torch.zeros(N, device=dev)
        for t in reversed(range(T)):
            nv = last_v if t == T - 1 else vals[t + 1]
            delta = rews[t] + cfg.gamma * nv * (1 - dones[t]) - vals[t]
            gae = delta + cfg.gamma * cfg.lam * (1 - dones[t]) * gae
            adv[t] = gae
        ret = adv + vals
        flat = {k: torch.stack(buf[k]).flatten(0, 1) for k in keys}
        A = torch.stack(acts).flatten(0, 1)
        LP, ADV, RET, V = torch.stack(logps).flatten(0, 1), adv.flatten(), ret.flatten(), vals.flatten()
        step += T * N
        rollout_s = time.time() - it0

        # ---------------------------------------------------------------- learn
        net.train()
        for g in opt.param_groups:
            g["lr"] = lr_at(cfg, step)
        total = T * N
        losses = collections.defaultdict(float)
        n_up = 0
        for _ in range(cfg.epochs):
            perm = torch.randperm(total, device=dev)
            for i in range(0, total, cfg.minibatch):
                idx = perm[i:i + cfg.minibatch]
                pic, vec, mask = make_obs(*(flat[k][idx] for k in
                                            ("target", "canvas", "left", "budget", "comp", "painting", "brush")))
                _, lp, ent, v = policy(pic, vec, mask, acts=A[idx])
                adv_b = ADV[idx]
                adv_b = (adv_b - adv_b.mean()) / (adv_b.std() + 1e-8)
                ratio = torch.exp(lp - LP[idx])
                pg = -torch.min(ratio * adv_b, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv_b).mean()
                v_clip = V[idx] + (v - V[idx]).clamp(-cfg.clip, cfg.clip)
                vl = torch.max((v - RET[idx]) ** 2, (v_clip - RET[idx]) ** 2).mean()
                loss = pg + cfg.value_coef * vl - cfg.entropy * ent.mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad)
                opt.step()
                losses["policy"] += pg.item(); losses["value"] += vl.item(); losses["entropy"] += ent.mean().item()
                n_up += 1
        env.bank.refresh(cfg.bank_refresh)
        it_s = time.time() - it0

        # ---------------------------------------------------------------- log, curriculum, save
        sps = T * N / it_s
        w = writer.add_scalar
        w("Policy/Entropy", losses["entropy"] / n_up, step)
        w("Losses/Policy Loss", losses["policy"] / n_up, step)
        w("Losses/Value Loss", losses["value"] / n_up, step)
        w("Policy/Learning Rate", lr_at(cfg, step), step)
        w("Speed/Steps per second", sps, step)
        w("Speed/Rollout share", rollout_s / it_s, step)
        w("Environment/Lesson Number/complexity", lesson, step)
        line = f"{step:>11,}  {R.LESSONS[lesson][0]:8s} {sps:7.0f}/s"
        if stats:
            cat = {k: torch.cat(v) for k, v in stats.items()}
            cur = cat["complexity"] == env.complexity
            window.extend(cat["return"][cur].tolist())
            in_lesson += int(cur.sum())
            w("Environment/Cumulative Reward", cat["return"].mean().item(), step)
            w("Environment/Episode Length", (cat["budget"] * 2).mean().item(), step)
            for k, tag in (("score", "Score"), ("match", "Match"), ("idle", "Idle Strokes"),
                           ("wasted", "Wasted Strokes"), ("budget", "Budget")):
                w("Painter/" + tag, cat[k].mean().item(), step)
            line += (f"  reward {cat['return'].mean():.3f}  match {cat['match'].mean():.3f}"
                     f"  idle {cat['idle'].mean():.3f}  entropy {losses['entropy'] / n_up:.2f}")
            thr = R.LESSONS[lesson][2]
            if thr is not None and in_lesson >= cfg.lesson_min and len(window) == window.maxlen \
                    and sum(window) / len(window) >= thr:
                lesson += 1
                print(f"--> lesson {R.LESSONS[lesson][0]} at step {step:,} "
                      f"(last {len(window)} paintings averaged {sum(window) / len(window):.3f} >= {thr})")
                env.set_complexity(R.LESSONS[lesson][1])
                window.clear()
                in_lesson = 0
        print(line, flush=True)
        if step >= next_ckpt:
            greedy = evaluate_greedy()
            w("Painter/Score (top choice)", greedy, step)
            print(f"{'':>11}  top-choice score on {R.LESSONS[lesson][0]}: {greedy:.3f} "
                  f"(sampled training paintings above; play.py, Unity and the web use the top choice)")
            save(True)
            next_ckpt += cfg.checkpoint_every
        else:
            save(False)
    save(True)
    writer.close()


if __name__ == "__main__":
    main()
