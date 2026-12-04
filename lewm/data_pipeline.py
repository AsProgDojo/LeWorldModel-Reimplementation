from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, random_split

from lewm.config import Config
from lewm.dataset import HDF5WindowDataset
from lewm.preprocessing import ZScoreNormalizer, build_zscore_normalizer, preprocess_pixels


class SampleTransform:
    """
    Image preprocessing for "pixels" and z-scoring for the other columns.
    A class, not a closure, so DataLoader workers can pickle it.
    """

    def __init__(self, image_size: int, normalizers: dict[str, ZScoreNormalizer]):
        self.image_size = image_size
        self.normalizers = normalizers

    def __call__(self, sample: dict) -> dict:
        sample = dict(sample)
        sample["pixels"] = preprocess_pixels(sample["pixels"], self.image_size)
        for key, normalizer in self.normalizers.items():
            sample[key] = normalizer(sample[key])
        return sample


def build_dataset(config: Config, data_dir: str | Path) -> HDF5WindowDataset:
    """
    The windows of <data_dir>/<dataset_name> with the transforms of the
    original's train.py. Normalization statistics come from the whole column of
    the whole dataset, so they are computed before the train/val split.
    """
    data = config.data
    dataset = HDF5WindowDataset(
        Path(data_dir) / data.dataset_name,
        num_steps=data.num_steps,
        frameskip=data.frameskip,
        keys_to_load=data.keys_to_load,
        keys_to_cache=data.keys_to_cache,
    )
    normalizers = {
        key: build_zscore_normalizer(dataset.column_data(key))
        for key in data.keys_to_load
        if not key.startswith("pixels")
    }
    dataset.transform = SampleTransform(config.model.image_size, normalizers)
    return dataset


def build_loaders(config: Config, dataset: Dataset) -> tuple[DataLoader, DataLoader]:
    """
    Split and loaders as in the original's train.py: a random split of the
    windows (not of the episodes), and one generator, seeded with config.seed,
    that first draws the split and then shuffles the training set.
    """
    generator = torch.Generator().manual_seed(config.seed)
    train_split = config.data.train_split
    train_set, val_set = random_split(
        dataset, [train_split, 1 - train_split], generator=generator
    )

    settings = {
        "batch_size": config.training.batch_size,
        "num_workers": config.loader.num_workers,
        "persistent_workers": config.loader.persistent_workers,
        "prefetch_factor": config.loader.prefetch_factor,
        "pin_memory": config.loader.pin_memory,
    }
    train_loader = DataLoader(
        train_set, **settings, shuffle=True, drop_last=True, generator=generator
    )
    val_loader = DataLoader(val_set, **settings, shuffle=False, drop_last=False)
    return train_loader, val_loader