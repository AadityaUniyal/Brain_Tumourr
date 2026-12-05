"""Fast, side-effect-free import of the MONAI pieces we use.

`import monai` eagerly imports optional integrations (transformers -> tensorflow, mlflow, ...)
when they are installed, which costs 30-60 s on some machines (and on Kaggle images). We hide
those optional packages *only during* the MONAI import; MONAI treats them as absent and the
networks/losses we use do not need them. Packages that were already imported are untouched.
"""
from __future__ import annotations

import sys

_OPTIONAL = ("transformers", "tensorflow", "mlflow", "tensorboard", "ignite", "wandb", "clearml")


def _import():
    blocked = [name for name in _OPTIONAL if name not in sys.modules]
    for name in blocked:
        sys.modules[name] = None  # type: ignore[assignment]  # makes `import name` raise ImportError
    try:
        from monai.inferers import sliding_window_inference
        from monai.losses import DiceLoss
        from monai.networks.nets import SegResNet
    finally:
        for name in blocked:
            if sys.modules.get(name, "sentinel") is None:
                del sys.modules[name]
    return SegResNet, DiceLoss, sliding_window_inference


SegResNet, DiceLoss, sliding_window_inference = _import()
