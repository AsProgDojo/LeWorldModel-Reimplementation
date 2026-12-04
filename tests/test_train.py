import math
from dataclasses import asdict, replace

import pytest
import yaml

from lewm.inspect_data import inspect_dataset
from lewm.train import main, train
from test_data_pipeline import make_config


def small_run_config(tmp_path):
    config = make_config(tmp_path)
    return replace(config, output_dir=str(tmp_path / "runs"))


def test_train_runs_from_a_dataset_file(tmp_path):
    config = small_run_config(tmp_path)

    result = train(config, tmp_path)

    # 2 raw action dimensions * frameskip 2
    assert result.model.action_encoder.patch_embed.in_channels == 4
    assert len(result.validation_history) == config.training.num_epochs
    # finite although the windows at episode ends contain NaN actions
    assert all(math.isfinite(epoch["loss"]) for epoch in result.validation_history)
    assert (result.run_dir / "lewm_weights.ckpt").exists()


def test_command_line_entry_point(tmp_path):
    config = small_run_config(tmp_path)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(asdict(config)), encoding="utf-8")

    result = main(["--config", str(path), "--data-dir", str(tmp_path),
                   "--epochs", "1", "--subdir", "cli"])

    assert result.run_dir == tmp_path / "runs" / "cli"
    assert len(result.validation_history) == 1


def test_too_little_data_for_one_batch_is_reported(tmp_path):
    config = small_run_config(tmp_path)
    config = replace(config, training=replace(config.training, batch_size=64))

    with pytest.raises(ValueError, match="No training batches"):
        train(config, tmp_path)


def test_inspection_reports_the_file(tmp_path):
    config = small_run_config(tmp_path)

    report = inspect_dataset(config, tmp_path)

    assert report["episodes"] == 3
    assert report["total_steps"] == 38
    assert report["frame_shape"] == (32, 32, 3)
    assert report["action_dim"] == 2
    assert report["action_nan_rows"] == report["action_nan_rows_at_episode_end"] == 3
    assert report["windows"] == 18
    assert report["train_windows"] + report["val_windows"] == 18
    assert report["warnings"] == []