# CURE Deraining

Image deraining using Continuous-time Unfolding with Restoration (CURE).

## Layout

- `dataset.py` — paired LQ/HQ image dataset for Rain100L-style folders.
- `models/cure.py` — CURE assembly and optimization-time state loop.
- `models/cure_blocks.py` — convolutional, HIN/CA, SFT, and U-Net prior blocks.
- `models/cure_dynamics.py` — degradation fields, exponential SSM, and SAM state updates.
- `models/cure_stage.py` — one complete unfolding transition.
- `models/` — model registry and baseline implementations.
- `configs/derain_airnet.json` — AirNet CVPR 2022 baseline adapted to the shared trainer.
- `losses.py` — extensible loss registry.
- `engine/trainer.py` — shared train/eval loops.
- `train.py` — config-driven training entry point.
- `evaluate.py` — checkpoint evaluation entry point.
- `configs/` — experiment configurations.

## Data

Expected deraining layout:

```text
data/Rain100L/
  lq/rain-001.png
  hq/norain-001.png
```

## Run

Train CURE (best model, test PSNR ≈ 36.6 on Rain100L):

```bash
python train.py --config configs/derain_cure.json
```

Train the optimization-time SSM with one stage shared across all unfolding
steps:

```bash
python train.py --config configs/derain_cure_shared.json
```

The shared model can be evaluated beyond its six-step training depth. The
dynamics validation reports the per-step restoration metrics, relative
fixed-point residual, input-perturbation gain, the observed exponential SSM
decay, and an empirical four-block small-gain matrix:

```bash
python validate_dynamics.py \
  --checkpoint runs/cure_shared_rain100l/best.pt \
  --steps 0,1,2,4,6,8,12,16 \
  --perturbations 0.001,0.003,0.01
```

Use `configs/derain_cure_shared_unconstrained.json` as the matched shared-stage
control and `configs/derain_cure_shared_rain100h.json` for Rain100H. The
theoretical statements, proofs, assumptions, and interpretation limits are in
`docs/shared_stage_theory.md`.

Train DGUNet baseline:

```bash
python train.py --config configs/derain_dgunet.json
```

Train AirNet baseline:

```bash
python train.py --config configs/derain_airnet.json
```

Evaluate:

```bash
python evaluate.py --checkpoint runs/<experiment>/best.pt --split test
```

Training writes a machine-readable log to each run directory:

```text
runs/<experiment>/train_log.jsonl
```

## Extending

Add a model class and register it in `models/__init__.py`:

```python
from .my_dun import MyDUN

MODEL_REGISTRY["my_dun"] = MyDUN
```

Add model-specific losses by decorating an `nn.Module` in `losses.py`:

```python
@register_loss("my_dun_loss")
class MyDUNLoss(nn.Module):
    def forward(self, output, target, batch=None):
        ...
```

Then select them from a JSON config:

```json
{
  "model": {"name": "my_dun", "args": {}},
  "loss": {"name": "my_dun_loss", "args": {}}
}
```
