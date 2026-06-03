# CURE Deraining Experiments

This repository now contains a small image-restoration experiment framework for
deraining. It is intentionally registry-based so future DUN/DGUNet variants can
bring their own model class and loss without changing the training loop.

## Layout

- `dataset.py`: paired LQ/HQ image dataset for Rain100L-style folders.
- `models/`: model registry. `dgunet` is the DGUNet deraining baseline adapted
  from the official CVPR 2022 repository. `continuous_unfolding` is a minimal
  verification model for `docs/method.md`.
- `losses.py`: extensible loss registry with single-output and multi-stage
  output support.
- `engine/trainer.py`: shared train/eval loops.
- `train.py`: config-driven training entry point.
- `evaluate.py`: checkpoint evaluation entry point.
- `configs/derain_dgunet.json`: Rain100L DGUNet baseline config.

## Data

Expected deraining layout:

```text
data/Rain100L/
  lq/rain-001.png
  hq/norain-001.png
```

## Run

```bash
python train.py --config configs/derain_dgunet.json
python evaluate.py --checkpoint runs/derain_dgunet_rain100l/best.pt --split test
```

Minimal verification of the continuous-time exponential unfolding idea:

```bash
python train.py --config configs/derain_minimal_cure.json
python evaluate.py --checkpoint runs/derain_minimal_cure_dun_rain100l/best.pt --split test
```

Fast smoke test for the same model:

```bash
python train.py --config configs/derain_minimal_cure_smoke.json
python evaluate.py --checkpoint runs/derain_minimal_cure_smoke/best.pt --split test
```

Training writes a machine-readable log to each run directory:

```text
runs/<experiment>/train_log.jsonl
```

Each validation epoch records `lr`, `train`, `val`, `best_psnr`, `improved`,
`epoch_seconds`, and total elapsed time. The final test pass appends a
`phase: "test"` record.

Legacy minimal prototype:

```bash
python train.py --config configs/derain_continuous_unfolding_minimal.json
python evaluate.py --checkpoint runs/derain_continuous_unfolding_minimal/best.pt --split test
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
