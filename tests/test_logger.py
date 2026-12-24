import datetime
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import main
from vidtok.modules.logger import ImageVideoLogger


class CollectiveModule:
    """Stands in for a model whose forward pass uses a collective op, e.g. FSQRegularizer."""

    training = False
    global_step = 1
    current_epoch = 0

    def __init__(self, save_dir):
        self.logger = SimpleNamespace(save_dir=save_dir)

    def log_images(self, batch, **kwargs):
        batch = batch.clone()
        dist.all_reduce(batch)
        return {"recs": batch}


def _worker(rank, logger_cls, tmp_path):
    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path}/init", rank=rank, world_size=2, timeout=datetime.timedelta(seconds=15)
    )
    from lightning.pytorch.utilities.rank_zero import rank_zero_only

    rank_zero_only.rank = rank
    logger = logger_cls(
        batch_frequency=1, max_samples=1, disabled=False, log_first_step=True, enable_autocast=False
    )
    logger.on_validation_batch_end(None, CollectiveModule(f"{tmp_path}/rank{rank}"), None, torch.zeros(1, 3, 8, 8), 0)
    # fails if the ranks have not taken part in the same collective ops
    value = torch.tensor([1.0])
    dist.all_reduce(value)
    assert value.item() == 2
    dist.destroy_process_group()


@pytest.mark.parametrize("logger_cls", [ImageVideoLogger, main.ImageLogger])
def test_logging_runs_on_all_ranks_but_saves_on_rank_zero(logger_cls, tmp_path):
    mp.spawn(_worker, args=(logger_cls, str(tmp_path)), nprocs=2)
    assert list(tmp_path.glob("rank0/**/*.png"))
    assert not list(tmp_path.glob("rank1/**/*.png"))
