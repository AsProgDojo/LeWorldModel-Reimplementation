import math
from dataclasses import replace

import pytest
import torch

from lewm.builders import build_model
from lewm.check_training import LimitedLoader, check_training, copy_last_frame_loss
from test_data_pipeline import make_config


def test_limited_loader_yields_only_the_first_batches():
    batches = list(range(10))

    limited = LimitedLoader(batches, 3)

    assert len(limited) == 3
    assert list(limited) == [0, 1, 2]
    assert list(limited) == [0, 1, 2]  # can be iterated again
    assert len(LimitedLoader(batches, 50)) == 10
    with pytest.raises(ValueError):
        LimitedLoader(batches, 0)


def test_copy_last_frame_loss_is_zero_for_a_still_scene(tmp_path):
    config = make_config(tmp_path)
    model = build_model(config, action_dim=2)
    frame = torch.randn(3, 1, 3, 28, 28)
    still = {"pixels": frame.repeat(1, 4, 1, 1, 1), "action": torch.randn(3, 4, 4)}
    moving = {"pixels": torch.randn(3, 4, 3, 28, 28), "action": torch.randn(3, 4, 4)}

    device = torch.device("cpu")
    assert copy_last_frame_loss(model, [still], 3, 1, device) == pytest.approx(0.0, abs=1e-10)
    assert copy_last_frame_loss(model, [moving], 3, 1, device) > 1e-6


def test_check_training_runs_a_few_batches_and_keeps_nothing(tmp_path):
    config = make_config(tmp_path)
    config = replace(config, output_dir=str(tmp_path / "runs"))

    report = check_training(config, tmp_path, train_batches=3, val_batches=1)

    assert report["steps"] == 3
    assert all(math.isfinite(value) for value in report.values())
    assert "peak_gpu_memory_gib" not in report  # the smoke config runs on the CPU
    assert not (tmp_path / "runs").exists()