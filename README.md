# torch_painter_agent

A reinforcement-learning painter, trained in plain PyTorch on the GPU. It copies a generated landscape onto a
blank 36 x 64 (9:16) canvas with a limited number of blocky strokes (rectangles, ellipses and upward triangles),
dipping its brush in a paint before every stroke. Few strokes give a bold poster of the big shapes, and more
give mountains, lakes, trees and houses. It paints in palette *slots*, not colours, so a finished painting can
be recoloured with any palette and drawn at any size, like a 1080 x 1920 phone wallpaper. It's an exhibit for the AI
Playground on [keithbsmith.com](https://keithbsmith.com).

**This is the same agent as the Painter in
[unity_ml-agents_exhibits](https://github.com/afewvowels/unity_ml-agents_exhibits)**, trained a different way.
There, Unity runs the world and ML-Agents trains the brain: 16 canvases per Unity build, each observation sent
from Unity to Python, about 600 decisions a second. Here the world is a few tensors, and thousands of canvases
advance together on the GPU, with nothing to send anywhere. The rules, observations, actions and brain files
are the same, so the two setups can be compared side by side:

| | unity_ml-agents_exhibits | torch_painter_agent |
| --- | --- | --- |
| World | Unity scene, C# (`PainterScenes.cs`, `PainterAgent.cs`) | `painter/env.py`, batched tensors |
| Trainer | ML-Agents PPO (`config/Painter.yaml`) | `train.py`, about 200 lines of PPO |
| Brain | ML-Agents ResNet + dense layers | `painter/model.py`: box heads lined up with the brush grid, box edges picked in order |
| Brain file | `.onnx` (ML-Agents format) | the same format: drops into the Unity scene |
| Watching | the Unity scene | `play.py` contact sheets, or load the `.onnx` in Unity |
| Logs | TensorBoard | TensorBoard, same tag names |

## How the painter works

- **The world.** A target landscape (sky, glow band, sun, clouds, mountains, hills, lake, trees, houses, depending
  on the lesson) and a blank canvas, both 36 x 64. A stroke is a box on a 2-pixel grid (18 columns x 32 rows of
  cells) filled with a rectangle, ellipse or upward triangle.
- **Dip, then paint.** Every stroke is two decisions. The dip picks a paint, and only paints the canvas still
  needs are offered. Then, with that paint on the brush, the paint decision picks the shape and the box.
- **What it sees.** A 17 x 64 x 36 picture (where each paint belongs in the target, where each paint is on its
  canvas, and what's still wrong), plus 813 numbers: strokes left, the budget, the lesson's complexity, the
  phase, the paint on the brush, and for each paint, how much of every row and column still needs it.
- **Reward.** The change in score after each stroke. Half of a picture's worth is spread over its pixels and
  half over the paints it uses, so a small sun counts as much as the sky's share. A perfect painting scores 1.0.
  A stroke that changes nothing while there's work left costs 0.01.
- **Budget.** The number of strokes per painting is a visitor slider on the exhibit (3 to 96), so training picks
  a different budget for every painting, from 0.35x to 2x the lesson's typical one.
- **Lessons.** Blocks (sky and ground) → Glow (+ glow band, sun, clouds) → Peaks (+ mountains) → Hills (+ hills,
  lake) → Village (+ trees and houses). Each moves on when the average reward over the last 2,000 paintings
  reaches 0.85 / 0.78 / 0.86 / 0.83.

## Files

- `painter/rules.py`: the rules in plain numpy: scene generator, brush, reward, observations and action
  masks. This is the reference, a copy of `sim/painter/painter_core.py` in the Unity repo.
- `painter/env.py`: the same rules batched on the GPU, plus the scene bank (targets made on the CPU, kept on
  the GPU, a slice refreshed every rollout).
- `painter/model.py`: the network, the choices, and ONNX export in ML-Agents' format. A box's edges are picked in
  order: left, then right knowing where the left went (only at or after it), and the same for top and bottom. With
  two interchangeable picks (torch-01), both learned "an edge, either one": sampled in training they made
  full-width strokes (0.58), but each pick's top choice landed on the same edge, a 2 x 2 dot (0.06).
- `train.py`: PPO with the curriculum, TensorBoard logging, checkpoints and `--resume`. The network runs in bfloat16
  on the GPU's tensor cores (`--amp 0` for float32). Every snapshot also paints 256 scenes taking the top choice,
  as Unity and the web page do, and logs it as Painter/Score (top choice).
- `check_env.py`: proves `env.py` matches `rules.py` move for move, checks an exported `.onnx` makes the same
  choices as PyTorch, then times the environment and network.
- `play.py`: paints with a brain (`.onnx` or `.pt`, from either repo) and draws a contact sheet at several budgets.

## Setup (Windows, NVIDIA GPU)

```powershell
cd D:\github\torch_painter_agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# PyTorch with CUDA: pick the command for your setup at https://pytorch.org/get-started/locally/
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## Use

```powershell
python check_env.py                                   # 1. rules match + speed test (do this first)
python train.py --run-id smoke --envs 256 --max-steps 300000 --bank 2000   # 2. a quick smoke test
python train.py --run-id torch-02                     # 3. a real run (60M decisions; --max-steps to change)
python train.py --run-id torch-02 --resume            #    carry on after stopping it
tensorboard --logdir runs                             #    charts
python play.py runs\torch-02\Painter-20971520.onnx --complexity 1 --out sheet.png
```

Every setting in `train.py`'s `Config` is a command-line flag (`--envs`, `--horizon`, `--minibatch`, `--lr`,
`--entropy`, `--gamma`, `--budget`, `--start-lesson` and so on). `runs/<run-id>/config.json` records what a run used.
Brains are saved every 2M decisions as `Painter-<step>.pt` (for `--resume` and play.py) and `Painter-<step>.onnx`
(for Unity, the web page, and play.py).

To compare with an ML-Agents brain: `python play.py <path to unity_ml-agents_exhibits>\results\painter-05\Painter\Painter-46999964.onnx`
gives painter-05's scores on the same scenes.
