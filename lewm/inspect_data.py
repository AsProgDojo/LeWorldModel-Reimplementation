import argparse
import os
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

from lewm.config import Config, load_config
from lewm.data_pipeline import build_dataset, build_loaders


def inspect_dataset(config: Config, data_dir: str | Path) -> dict:
    """
    Reports what is really in the dataset file, to check the assumptions the
    data pipeline makes. Returns the report; `warnings` lists broken ones.
    """
    path = Path(data_dir) / config.data.dataset_name
    report: dict = {"path": str(path), "size_gb": round(path.stat().st_size / 1e9, 3)}
    warnings: list[str] = []

    with h5py.File(path, "r") as file:
        report["columns"] = {
            name: f"shape={column.shape} dtype={column.dtype}" for name, column in file.items()
        }
        lengths = file["ep_len"][:]
        offsets = file["ep_offset"][:]
        total_steps = int(lengths.sum())
        report["episodes"] = len(lengths)
        report["total_steps"] = total_steps
        report["episode_length_min_mean_max"] = (
            int(lengths.min()), round(float(lengths.mean()), 1), int(lengths.max())
        )

        if not np.array_equal(offsets, np.cumsum(lengths) - lengths):
            warnings.append("ep_offset is not the running sum of ep_len")
        for key in config.data.keys_to_load:
            if file[key].shape[0] != total_steps:
                warnings.append(f"column {key} has {file[key].shape[0]} rows, not {total_steps}")

        pixels = file["pixels"]
        report["frame_shape"] = pixels.shape[1:]
        if pixels.dtype != np.uint8:
            warnings.append(f"pixels are {pixels.dtype}, expected uint8")
        if pixels.ndim != 4 or pixels.shape[-1] != 3:
            warnings.append(f"frames are {pixels.shape[1:]}, expected (H, W, 3)")
        elif pixels.shape[1] != pixels.shape[2]:
            warnings.append("frames are not square: our resize would change the aspect ratio")

        action = file["action"][:]
        nan_rows = np.isnan(action).any(axis=1)
        last_rows = offsets + lengths - 1
        report["action_dim"] = int(np.prod(action.shape[1:]))
        report["action_nan_rows"] = int(nan_rows.sum())
        report["action_nan_rows_at_episode_end"] = int(nan_rows[last_rows].sum())
        finite = action[~nan_rows]
        report["action_min_max"] = (float(finite.min()), float(finite.max()))

    dataset = build_dataset(config, data_dir)
    train_loader, val_loader = build_loaders(config, dataset)
    report["windows"] = len(dataset)
    report["train_windows"] = len(train_loader.dataset)
    report["val_windows"] = len(val_loader.dataset)
    report["train_batches_per_epoch"] = len(train_loader)
    sample = dataset[0]
    report["sample"] = {
        key: f"shape={tuple(value.shape)} dtype={value.dtype}" for key, value in sample.items()
    }
    dataset.close()

    report["warnings"] = warnings
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Describe a dataset file.")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--data-dir", default=os.environ.get("LOCAL_DATASET_DIR", "data"))
    arguments = parser.parse_args()

    report = inspect_dataset(load_config(arguments.config), arguments.data_dir)
    for name, value in report.items():
        if isinstance(value, dict):
            print(f"{name}:")
            for key, entry in value.items():
                print(f"    {key}: {entry}")
        else:
            print(f"{name}: {value}")


if __name__ == "__main__":
    main()