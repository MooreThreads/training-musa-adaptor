"""Install the AutoModel suite in each torchrun worker before importing the recipe."""

from pathlib import Path

import training_musa_adaptor as tma
from training_musa_adaptor.patches import automodel


def main():
    automodel.install(config_path=str(Path(__file__).with_name("automodel.toml")))
    from nemo_automodel.recipes.vlm import finetune

    if not tma.is_applied("automodel.import-boundary.device-compat"):
        raise RuntimeError("AutoModel MUSA root hook did not apply")
    finetune.main()


if __name__ == "__main__":
    main()
