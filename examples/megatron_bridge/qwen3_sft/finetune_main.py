"""Full-parameter SFT entrypoint with format auto-detection."""

from __future__ import annotations

import argparse
import dataclasses
import logging
import os
from functools import partial
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)
SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = Path(
    os.getenv("WORKSPACE_ROOT") or os.getenv("REPO_ROOT") or Path.cwd()
).resolve()
DEFAULT_CONFIG_FILE = SCRIPT_DIR / "conf/qwen3_30b_a3b_sft_adam.yaml"
DEFAULT_MODEL_PATH = Path("/ipfs/models/Qwen3-30B-A3B")


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-file", type=Path, default=DEFAULT_CONFIG_FILE)
    parser.add_argument(
        "--init",
        "--init-ckpt",
        "--model-path",
        dest="init",
        type=Path,
        default=os.getenv("SFT_INIT_CKPT")
        or os.getenv("SFT_MODEL_PATH")
        or DEFAULT_MODEL_PATH,
        help="HuggingFace model directory or native Megatron checkpoint (root or iter_* directory).",
    )
    parser.add_argument(
        "--tokenizer-path",
        type=Path,
        default=os.getenv("SFT_TOKENIZER_PATH"),
        help="Local tokenizer directory. Defaults to the tokenizer in the model directory or the one recorded by Bridge.",
    )
    parser.add_argument(
        "--accelerator",
        choices=("musa", "cuda"),
        default=os.getenv("ACCELERATOR_BACKEND", "musa"),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build and print config without starting training",
    )
    parser.add_argument("--debug", action="store_true")
    return parser.parse_known_args()


def latest_iter_dir(checkpoint: Path) -> Path:
    """Resolve a Bridge or Megatron-LM checkpoint root to its iteration."""
    if any(
        (checkpoint / name).is_file()
        for name in ("run_config.yaml", "metadata.json", "common.pt")
    ):
        return checkpoint
    tracker = checkpoint / "latest_checkpointed_iteration.txt"
    content = tracker.read_text().strip()
    return (
        checkpoint / "release"
        if content.lower() == "release"
        else checkpoint / f"iter_{int(content):07d}"
    )


def resolve_tokenizer(checkpoint: Path, explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.resolve()
    if any(
        (checkpoint / name).is_file()
        for name in ("config.json", "tokenizer.json", "tokenizer_config.json")
    ):
        return checkpoint
    run_config = latest_iter_dir(checkpoint) / "run_config.yaml"
    if run_config.is_file():
        from megatron.bridge.training.checkpointing import read_run_config

        recorded = (
            read_run_config(str(run_config)).get("tokenizer", {}).get("tokenizer_model")
        )
        if recorded and Path(recorded).is_dir():
            return Path(recorded).resolve()
        raise FileNotFoundError(
            f"Tokenizer directory {recorded!r} from {run_config} is unavailable. Pass --tokenizer-path."
        )
    return checkpoint


def tokenizer_vocab_size(tokenizer_path: Path) -> int:
    from transformers import AutoTokenizer

    return len(
        AutoTokenizer.from_pretrained(str(tokenizer_path), local_files_only=True)
    )


def provider_from_hf(checkpoint: Path) -> Any:
    from megatron.bridge import AutoBridge

    return AutoBridge.from_hf_pretrained(str(checkpoint)).to_megatron_provider(
        load_weights=False
    )


def provider_from_megatron_ckpt(checkpoint: Path, tokenizer_path: Path) -> Any:
    """Read the native Bridge provider or rebuild one from Megatron-LM training args."""
    iter_dir = latest_iter_dir(checkpoint)
    if (iter_dir / "run_config.yaml").is_file():
        from megatron.bridge.training.model_load_save import load_model_config

        provider, _ = load_model_config(str(iter_dir))
        return provider

    from megatron.bridge.models.gpt_provider import GPTModelProvider
    from megatron.bridge.models.mla_provider import MLAModelProvider
    from megatron.core.dist_checkpointing import load_common_state_dict
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_decoder_block_spec
    from megatron.training.argument_utils import core_transformer_config_from_args

    try:
        state_dict = load_common_state_dict(str(iter_dir))
    except (
        Exception
    ) as exc:  # legacy common.pt holds objects torch refuses under weights_only
        import torch

        LOGGER.warning(
            "Falling back to trusted torch.load for %s (%s)",
            iter_dir / "common.pt",
            exc,
        )
        state_dict = torch.load(
            iter_dir / "common.pt", map_location="cpu", weights_only=False
        )

    megatron_args = state_dict["args"]
    core_config = core_transformer_config_from_args(megatron_args)
    provider_cls = (
        MLAModelProvider
        if getattr(megatron_args, "multi_latent_attention", False)
        else GPTModelProvider
    )
    provider_fields = {field.name for field in dataclasses.fields(provider_cls)}
    kwargs = {
        name: getattr(core_config, name)
        for name in provider_fields
        if hasattr(core_config, name)
    }

    # An explicit vocab_size is treated as final by Bridge (no re-padding), so the
    # pretraining padded size keeps embedding/output shapes identical.
    kwargs["vocab_size"] = int(
        getattr(megatron_args, "padded_vocab_size", None)
        or getattr(megatron_args, "vocab_size", None)
        or tokenizer_vocab_size(tokenizer_path)
    )
    kwargs["make_vocab_size_divisible_by"] = int(
        getattr(megatron_args, "make_vocab_size_divisible_by", 128)
    )

    try:
        import transformer_engine  # noqa: F401

        have_te = True
    except ImportError:
        have_te = False
    kwargs["transformer_layer_spec"] = partial(
        get_gpt_decoder_block_spec, use_transformer_engine=have_te
    )

    LOGGER.info(
        "Building %s from %s: layers=%s hidden=%s experts=%s mtp=%s tp=%s pp=%s vocab=%s",
        provider_cls.__name__,
        iter_dir,
        kwargs.get("num_layers"),
        kwargs.get("hidden_size"),
        kwargs.get("num_moe_experts"),
        kwargs.get("mtp_num_layers"),
        kwargs.get("tensor_model_parallel_size"),
        kwargs.get("pipeline_model_parallel_size"),
        kwargs.get("vocab_size"),
    )
    return provider_cls(**kwargs)


def sft_config(provider: Any, tokenizer_path: Path) -> Any:
    from megatron.bridge.data.builders import (
        ChatSFTPreprocessingConfig,
        DirectHFSFTDatasetConfig,
        HFDatasetSourceConfig,
    )
    from megatron.bridge.recipes.common import _sft_common

    config = _sft_common()
    config.model = provider
    config.tokenizer.tokenizer_model = str(tokenizer_path)
    config.dataset = DirectHFSFTDatasetConfig(
        seq_length=config.model.seq_length,
        source=HFDatasetSourceConfig(
            path_or_dataset="parquet",
            split="train",
            load_kwargs={
                "data_files": {
                    "train": str(
                        Path(os.environ["SFT_DATA_PATH"]) / "data/train-*.parquet"
                    )
                },
            },
        ),
        preprocessing=ChatSFTPreprocessingConfig(loss_mode="assistant"),
        hf_processor_path=str(tokenizer_path),
        dataloader_type="single",
        do_validation=False,
        do_test=False,
    )
    config.checkpoint.pretrained_checkpoint = None
    config.checkpoint.load = None
    return config


def main() -> None:
    args, cli_overrides = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    from importlib.metadata import version

    import megatron.bridge.training.config as _bcfg
    import megatron.bridge.training.flex_dispatcher_backend as _fdb
    from packaging.version import Version

    _orig_validate_fdb = _fdb.validate_flex_dispatcher_backend

    def _musa_validate_fdb(model_config):
        import torch

        if (
            getattr(model_config, "moe_token_dispatcher_type", None) == "flex"
            and getattr(model_config, "moe_flex_dispatcher_backend", None) == "deepep"
            and torch.cuda.get_device_properties(0).name.startswith("MTT")
        ):
            return
        return _orig_validate_fdb(model_config)

    # Older example deployments use this local check. On 0.7.1 the adaptor
    # validates both the S5000 and the actual DeepEP backend for all callers.
    if Version(version("megatron-bridge")) < Version("0.7"):
        _fdb.validate_flex_dispatcher_backend = _musa_validate_fdb
        _bcfg.validate_flex_dispatcher_backend = _musa_validate_fdb

    init_path = args.init.resolve()
    is_hf = (init_path / "config.json").is_file()
    tokenizer_path = resolve_tokenizer(init_path, args.tokenizer_path)
    provider = (
        provider_from_hf(init_path)
        if is_hf
        else provider_from_megatron_ckpt(init_path, tokenizer_path)
    )

    # Configs interpolate tokenizer_model / pretrained_checkpoint from this env var.
    os.environ["SFT_MODEL_PATH"] = str(tokenizer_path)
    os.environ.setdefault(
        "SFT_DATA_PATH", str(WORKSPACE_ROOT / "data/tulu3-sft-mixture-clean")
    )
    os.environ.setdefault(
        "SFT_OUTPUT_DIR", str(WORKSPACE_ROOT / "outputs/megatron_bridge_sft")
    )
    os.environ.setdefault(
        "CKPT_DIR", str(Path(os.environ["SFT_OUTPUT_DIR"]) / "checkpoints")
    )
    os.environ["ACCELERATOR_BACKEND"] = args.accelerator
    if args.accelerator == "musa":
        # MUSA patches come from the image's training_musa_adaptor (auto-applied on import).
        os.environ["NVTE_FRAMEWORK"] = "musa"
    elif os.environ.get("NVTE_FRAMEWORK") == "musa":
        os.environ.pop("NVTE_FRAMEWORK")

    from megatron.bridge.training.finetune import finetune
    from megatron.bridge.training.gpt_step import forward_step
    from megatron.bridge.training.utils.omegaconf_utils import (
        process_config_with_overrides,
    )

    config = sft_config(provider, tokenizer_path)
    config = process_config_with_overrides(
        config,
        config_filepath=str(args.config_file),
        cli_overrides=cli_overrides or None,
    )
    config.tokenizer.tokenizer_model = str(tokenizer_path)
    config.checkpoint.pretrained_checkpoint = str(config.checkpoint.load or init_path)

    if int(os.getenv("RANK", "0")) == 0:
        LOGGER.info(
            "Initialization: %s %s",
            "HuggingFace" if is_hf else "Megatron checkpoint",
            init_path,
        )
        config.print_yaml()
    if args.dry_run:
        return

    try:
        finetune(config=config, forward_step_func=forward_step)
    finally:
        import torch.distributed as distributed

        if distributed.is_initialized():
            distributed.destroy_process_group()


if __name__ == "__main__":
    main()
