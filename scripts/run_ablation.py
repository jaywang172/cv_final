from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from weak_hybridmamba.train import run  # noqa: E402


VARIANTS = {
    "unet_scribble": {
        "model": {"name": "unet"},
        "data": {"weak_label": "scribble"},
    },
    "hybrid_scribble": {
        "model": {"name": "weak_hybridmamba", "mamba_layers": 2, "attn_layers": 1},
        "data": {"weak_label": "scribble"},
    },
    "mamba_heavy": {
        "model": {"name": "weak_hybridmamba", "mamba_layers": 4, "attn_layers": 0},
        "data": {"weak_label": "scribble"},
    },
    "attention_heavy": {
        "model": {"name": "weak_hybridmamba", "mamba_layers": 0, "attn_layers": 3},
        "data": {"weak_label": "scribble"},
    },
    "unet_full_label": {
        "model": {"name": "unet"},
        "data": {"weak_label": None},
    },
}


def deep_update(base: dict, updates: dict) -> dict:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_update(base[key], value)
        else:
            base[key] = value
    return base


def main() -> None:
    parser = argparse.ArgumentParser(description="Run predefined Synapse ablations.")
    parser.add_argument("--config", default="configs/synapse.yaml")
    parser.add_argument("--variant", choices=sorted(VARIANTS), action="append")
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)

    variants = args.variant or list(VARIANTS)
    for name in variants:
        cfg = copy.deepcopy(base_cfg)
        deep_update(cfg, VARIANTS[name])
        if args.epochs is not None:
            cfg["training"]["epochs"] = args.epochs
        cfg["training"]["output_dir"] = str(Path("outputs") / "ablations" / name)
        print(f"\n=== Running ablation: {name} ===")
        run(cfg)


if __name__ == "__main__":
    main()
