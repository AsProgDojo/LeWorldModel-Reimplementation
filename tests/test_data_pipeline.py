from dataclasses import replace

import numpy as np
import torch

from lewm.config import load_config
from lewm.data_pipeline import build_dataset, build_loaders
from lewm.dataset import HDF5WindowDataset
from lewm.preprocessing import preprocess_pixels
from test_dataset import KEYS, write_synthetic_h5

# num_steps 4 (history 3 + 1), frameskip 2 -> span 8
LENGTHS = (12, 6, 20)
NUM_WINDOWS = (12 - 7) + 0 + (20 - 7)  # 18


def make_config(tmp_path, **loader):
    write_synthetic_h5(tmp_path / "synthetic.h5", lengths=LENGTHS, image_size=32)
    config = load_config("configs/smoke.yaml")
    return replace(
        config,
        data=replace(config.data, frameskip=2, dataset_name="synthetic.h5"),
        training=replace(config.training, batch_size=4),
        loader=replace(config.loader, **loader),
    )


def raw_dataset(tmp_path, config):
    return HDF5WindowDataset(
        tmp_path / "synthetic.h5", config.data.num_steps, config.data.frameskip, KEYS
    )


def window_starts(subset):
    return [subset.dataset.windows[index] for index in subset.indices]


def test_images_are_preprocessed_to_the_model_size(tmp_path):
    config = make_config(tmp_path)

    sample = build_dataset(config, tmp_path)[3]
    raw = raw_dataset(tmp_path, config)[3]

    size = config.model.image_size
    assert sample["pixels"].shape == (4, 3, size, size)
    assert sample["pixels"].dtype == torch.float32
    assert torch.allclose(sample["pixels"], preprocess_pixels(raw["pixels"], size))


def test_columns_are_z_scored_with_statistics_of_the_whole_column(tmp_path):
    config = make_config(tmp_path)
    dataset = build_dataset(config, tmp_path)

    # statistics per raw action dimension, over all rows without NaN, sample std
    column = dataset.column_data("action")
    valid = column[~np.isnan(column).any(axis=1)]
    mean = torch.from_numpy(valid.mean(axis=0))
    std = torch.from_numpy(valid.std(axis=0, ddof=1))

    raw = raw_dataset(tmp_path, config)[2]["action"].reshape(8, 2)
    expected = ((raw - mean) / std).reshape(4, 4).float()
    assert torch.allclose(dataset[2]["action"], expected, atol=1e-5)

    proprio = dataset.column_data("proprio")
    expected_proprio = (raw_dataset(tmp_path, config)[2]["proprio"]
                        - torch.from_numpy(proprio.mean(axis=0))
                        ) / torch.from_numpy(proprio.std(axis=0, ddof=1))
    assert torch.allclose(dataset[2]["proprio"], expected_proprio, atol=1e-5)


def test_nan_actions_survive_normalization(tmp_path):
    config = make_config(tmp_path)
    dataset = build_dataset(config, tmp_path)

    last_window_of_episode_0 = dataset[4]

    # the training step replaces these with 0, the normalized mean
    assert torch.isnan(last_window_of_episode_0["action"]).any()


def test_split_is_over_windows_and_reproducible(tmp_path):
    config = make_config(tmp_path)
    dataset = build_dataset(config, tmp_path)

    train, val = build_loaders(config, dataset)
    again, _ = build_loaders(config, dataset)

    # 0.9 of 18 windows: floor gives 16 and 1, the remaining one goes to train
    assert len(dataset) == NUM_WINDOWS
    assert (len(train.dataset), len(val.dataset)) == (17, 1)
    assert sorted(train.dataset.indices + val.dataset.indices) == list(range(NUM_WINDOWS))
    assert train.dataset.indices == again.dataset.indices

    other, _ = build_loaders(replace(config, seed=config.seed + 1), dataset)
    assert other.dataset.indices != train.dataset.indices

    # windows of one episode land on both sides, as in the original
    assert {episode for episode, _ in window_starts(val.dataset)} <= {
        episode for episode, _ in window_starts(train.dataset)
    }


def test_loader_batches_and_lengths(tmp_path):
    config = make_config(tmp_path)

    train, val = build_loaders(config, build_dataset(config, tmp_path))
    batch = next(iter(train))

    size = config.model.image_size
    assert batch["pixels"].shape == (4, 4, 3, size, size)
    assert batch["action"].shape == (4, 4, 4)
    assert batch["proprio"].shape == (4, 4, 3)
    assert len(train) == 17 // 4  # drop_last
    assert len(val) == 1  # the single validation window is kept


def test_training_order_changes_between_epochs_and_repeats_with_the_seed(tmp_path):
    config = make_config(tmp_path)
    dataset = build_dataset(config, tmp_path)

    def two_epochs():
        train, _ = build_loaders(config, dataset)
        return [torch.cat([batch["proprio"][:, 0, 0] for batch in train]) for _ in range(2)]

    first, second = two_epochs(), two_epochs()

    assert not torch.equal(first[0], first[1])
    assert torch.equal(first[0], second[0]) and torch.equal(first[1], second[1])


def test_loading_with_worker_processes(tmp_path):
    plain = make_config(tmp_path)
    workers = replace(
        plain,
        loader=replace(plain.loader, num_workers=2, persistent_workers=True, prefetch_factor=2),
    )
    dataset = build_dataset(plain, tmp_path)
    dataset[0]  # the file is open in this process; workers must open their own

    _, expected = build_loaders(plain, dataset)
    _, loader = build_loaders(workers, dataset)

    for a, b in zip(loader, expected):
        assert torch.equal(a["pixels"], b["pixels"])
        assert torch.equal(a["proprio"], b["proprio"])