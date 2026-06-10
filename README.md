# CURE Deraining

Image deraining using Continuous-time Unfolding with Restoration (CURE).

## Layout

- `dataset.py` — paired LQ/HQ image dataset for Rain100L-style folders.
- `models/` — model registry (`cure_sam_unet` for CURE, `dgunet` for baseline).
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
python train.py --config configs/derain_cure_sam_unet2_hinca_implicit.json
```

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
