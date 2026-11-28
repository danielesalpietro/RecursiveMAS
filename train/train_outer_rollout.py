#!/usr/bin/env python3
"""Outer-loop trainer for the sequential styles with inference-aligned latents.

Same command line as train_outer.py (only --style sequential_light / sequential_scaled), plus
--latent_length, --grad_rounds and --rollout_cache. See outer/sequential_rollout.py.

  python train_outer_rollout.py --style sequential_light --agent1_model_name_or_path ... ...
"""
import argparse

STYLES = ("sequential_light", "sequential_scaled")


def main() -> None:
    pre = argparse.ArgumentParser(add_help=False, description=__doc__)
    pre.add_argument("--style", required=True, choices=STYLES)
    _, rest = pre.parse_known_args()
    try:  # keep training output minimal: suppress datasets .map() progress bars
        import datasets as _datasets
        _datasets.disable_progress_bars()
    except Exception:
        pass
    from outer.sequential_rollout import main as family_main
    family_main(rest)


if __name__ == "__main__":
    main()
