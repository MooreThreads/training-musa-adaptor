"""ms-swift Trainer SFT entry with normal MUSA process-group cleanup."""

import torch
from swift.pipelines import sft_main


def main() -> None:
    sft_main()
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.musa.synchronize()
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
