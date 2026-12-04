import argparse
import os
from dataclasses import replace
from pathlib import Path

from lewm.config import Config, load_config, validate_config
from lewm.data_pipeline import build_dataset, build_loaders
from lewm.run import TrainingResult, run_training


def train(config: Config, data_dir: str | Path) -> TrainingResult:
    """
    Dataset -> loaders -> run_training. As in the original, config.seed only
    drives the split and the shuffling; nothing is seeded globally.
    """
    dataset = build_dataset(config, data_dir)
    train_loader, val_loader = build_loaders(config, dataset)
    if len(train_loader) == 0:
        raise ValueError(
            f"No training batches: {len(dataset)} windows, batch size {config.training.batch_size}"
        )
    return run_training(config, train_loader, val_loader, dataset.column_dim("action"))


def main(argv: list[str] | None = None) -> TrainingResult:
    parser = argparse.ArgumentParser(description="Train LeWM.")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument(
        "--data-dir",
        default=os.environ.get("LOCAL_DATASET_DIR", "data"),
        help="folder holding the dataset file (default: $LOCAL_DATASET_DIR or data)",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--subdir", default=None, help="run folder inside output_dir")
    arguments = parser.parse_args(argv)

    config = load_config(arguments.config)
    if arguments.epochs is not None:
        config = replace(config, training=replace(config.training, num_epochs=arguments.epochs))
    if arguments.subdir is not None:
        config = replace(config, subdir=arguments.subdir)
    validate_config(config)

    return train(config, arguments.data_dir)


# the guard is required: on Windows every DataLoader worker imports this module
if __name__ == "__main__":
    main()