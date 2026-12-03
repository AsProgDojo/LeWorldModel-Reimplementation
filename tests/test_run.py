import json
from dataclasses import asdict, replace

import pytest
import yaml

from lewm.config import load_config
from lewm.run import run_training
from lewm.smoke import ACTION_DIM, ListLogger, make_fake_batches
from test_loggers import install_fake_wandb

NUM_TRAIN_BATCHES = 3
NUM_EPOCHS = 2


def make_config(tmp_path):
    config = load_config("configs/smoke.yaml")
    training = replace(config.training, num_epochs=NUM_EPOCHS, batch_size=4)
    return replace(config, training=training, output_dir=str(tmp_path), subdir="run1")


def make_loaders(config):
    def make(count, seed):
        return make_fake_batches(
            count, config.training.batch_size, seed,
            config.model.image_size, config.data.num_steps,
        )

    return make(NUM_TRAIN_BATCHES, 0), make(2, 1)


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_run_training_writes_everything_to_the_run_directory(tmp_path):
    config = make_config(tmp_path)
    train, val = make_loaders(config)

    result = run_training(config, train, val, ACTION_DIM)

    run_dir = tmp_path / "run1"
    assert result.run_dir == run_dir
    assert len(result.validation_history) == NUM_EPOCHS
    for name in ("config.yaml", "metrics.jsonl", "weights_epoch_1.pt",
                 "weights_epoch_2.pt", "lewm_weights.ckpt"):
        assert (run_dir / name).exists(), name

    # config.yaml holds the whole resolved config
    saved = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert saved == asdict(config)


def test_scheduler_spans_all_training_steps(tmp_path):
    config = make_config(tmp_path)
    train, val = make_loaders(config)

    run_training(config, train, val, ACTION_DIM)

    lines = read_lines(tmp_path / "run1" / "metrics.jsonl")
    steps = [line for line in lines if "train/loss" in line]
    rates = [line["hparams/lr_model_opt"] for line in steps]

    assert [line["step"] for line in steps] == list(range(1, NUM_EPOCHS * NUM_TRAIN_BATCHES + 1))
    # warmup of max(1, int(0.01 * 6)) = 1 step from lr 0, then cosine down to eta_min = 0
    assert rates[0] == pytest.approx(config.training.learning_rate)
    assert rates[-1] == pytest.approx(0.0, abs=1e-9)
    assert max(rates) == pytest.approx(config.training.learning_rate)


def test_checkpoint_interval_and_sanity_batches_come_from_the_config(tmp_path):
    config = make_config(tmp_path)
    config = replace(
        config,
        training=replace(config.training, num_epochs=3, checkpoint_interval=2),
    )
    train, val = make_loaders(config)

    run_training(config, train, val, ACTION_DIM)

    run_dir = tmp_path / "run1"
    assert not (run_dir / "weights_epoch_1.pt").exists()
    assert (run_dir / "weights_epoch_2.pt").exists()
    assert (run_dir / "weights_epoch_3.pt").exists()


def test_a_logger_passed_in_is_used_and_not_closed(tmp_path):
    class CountingLogger(ListLogger):
        closed = 0

        def close(self):
            self.closed += 1

    config = make_config(tmp_path)
    train, val = make_loaders(config)
    logger = CountingLogger()

    run_training(config, train, val, ACTION_DIM, logger=logger)

    assert len(logger.records) == NUM_EPOCHS * NUM_TRAIN_BATCHES + NUM_EPOCHS
    assert logger.closed == 0
    assert not (tmp_path / "run1" / "metrics.jsonl").exists()


def test_wandb_is_used_only_when_enabled(tmp_path, monkeypatch):
    calls, run = install_fake_wandb(monkeypatch)
    config = make_config(tmp_path)
    config = replace(config, wandb=replace(config.wandb, enabled=True, entity="my-team"))
    train, val = make_loaders(config)

    run_training(config, train, val, ACTION_DIM)

    assert calls[0]["entity"] == "my-team"
    assert calls[0]["name"] == "lewm"
    assert calls[0]["id"] == "run1"
    assert calls[0]["config"] == asdict(config)
    assert len(run.logged) == NUM_EPOCHS * NUM_TRAIN_BATCHES + NUM_EPOCHS