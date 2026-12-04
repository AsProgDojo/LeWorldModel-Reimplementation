import argparse
import itertools
import os
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import torch

from lewm.config import Config, load_config, validate_config
from lewm.data_pipeline import build_dataset, build_loaders
from lewm.engine import move_to_device, validate
from lewm.models.jepa import JEPA
from lewm.run import run_training
from lewm.smoke import ListLogger, embedding_std, mean_over, shuffle_actions

# Our own debugging tool (not from the reference): a short training run on the
# real data to see that learning works. It is not a reproduction run.


class LimitedLoader:
    """The first `limit` batches of a loader (like Lightning's limit_train_batches)."""

    def __init__(self, loader, limit: int):
        if limit <= 0:
            raise ValueError("limit must be positive")
        self.loader = loader
        self.limit = limit

    def __len__(self) -> int:
        return min(self.limit, len(self.loader))

    def __iter__(self):
        return itertools.islice(self.loader, len(self))


class ProgressLogger(ListLogger):
    """Keeps all metrics and prints the training losses every few steps."""

    def __init__(self, every: int):
        super().__init__()
        self.every = every

    def log(self, metrics: dict[str, float], step: int) -> None:
        super().log(metrics, step)
        if "train/loss" in metrics and step % self.every == 0:
            print(
                f"step {step:5d}  pred_loss {metrics['train/pred_loss']:.4f}"
                f"  sigreg_loss {metrics['train/sigreg_loss']:.3f}",
                flush=True,
            )


@torch.no_grad()
def copy_last_frame_loss(
        model: JEPA, batches: list, history_size: int, num_preds: int, device: torch.device
) -> float:
    """
    The prediction error of "nothing changes": the embedding of each context
    frame used as the prediction of its target. A predictor that has learned
    the dynamics must do better than this.
    """
    model.eval()
    errors = []
    for batch in batches:
        emb = model.encode(move_to_device(batch, device))["emb"].float()
        errors.append((emb[:, :history_size] - emb[:, num_preds:]).square().mean().item())
    return sum(errors) / len(errors)


def check_training(
        config: Config,
        data_dir: str | Path,
        train_batches: int,
        val_batches: int,
        log_every: int = 50,
) -> dict[str, float]:
    """One short epoch with `run_training`; nothing is kept on disk."""
    dataset = build_dataset(config, data_dir)
    train_loader, val_loader = build_loaders(config, dataset)
    train_subset = LimitedLoader(train_loader, train_batches)
    val_subset = list(LimitedLoader(val_loader, val_batches))

    device = torch.device(config.training.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(config.seed)
    logger = ProgressLogger(log_every)

    start = time.time()
    with tempfile.TemporaryDirectory() as output_dir:
        short = replace(
            config,
            training=replace(config.training, num_epochs=1),
            output_dir=output_dir,
            subdir="",
        )
        result = run_training(
            short, train_subset, val_subset, dataset.column_dim("action"), logger=logger
        )
    seconds = time.time() - start

    history, preds = config.data.history_size, config.data.num_preds
    weight, precision = config.loss.sigreg_weight, config.training.precision
    real = validate(
        result.model, result.sigreg, val_subset, history, preds, weight, precision, device
    )
    shuffled = validate(
        result.model, result.sigreg, shuffle_actions(val_subset), history, preds,
        weight, precision, device,
    )
    std = embedding_std(result.model, val_subset, device)

    steps = [record for record in logger.records if "train/loss" in record]
    window = min(20, len(steps))
    first, last = slice(0, window), slice(-window, None)
    report = {
        "steps": len(steps),
        "first_loss": mean_over(steps, "train/loss", first),
        "last_loss": mean_over(steps, "train/loss", last),
        "first_pred_loss": mean_over(steps, "train/pred_loss", first),
        "last_pred_loss": mean_over(steps, "train/pred_loss", last),
        "first_sigreg_loss": mean_over(steps, "train/sigreg_loss", first),
        "last_sigreg_loss": mean_over(steps, "train/sigreg_loss", last),
        "val_pred_loss": real["pred_loss"],
        "val_pred_loss_shuffled_actions": shuffled["pred_loss"],
        "val_copy_last_frame_loss": copy_last_frame_loss(
            result.model, val_subset, history, preds, device
        ),
        "embedding_std_mean": std.mean().item(),
        "embedding_std_min": std.min().item(),
        "embedding_std_max": std.max().item(),
        "training_seconds": seconds,
    }
    if device.type == "cuda":
        report["peak_gpu_memory_gib"] = torch.cuda.max_memory_allocated() / 2**30
    dataset.close()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Short training run on the real data.")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--data-dir", default=os.environ.get("LOCAL_DATASET_DIR", "data"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--train-batches", type=int, default=300)
    parser.add_argument("--val-batches", type=int, default=20)
    parser.add_argument("--device", default=None, help="default: the config's device")
    arguments = parser.parse_args()

    config = load_config(arguments.config)
    training = replace(config.training, batch_size=arguments.batch_size)
    if arguments.device is not None:
        training = replace(training, device=arguments.device)
    config = replace(config, training=training)
    validate_config(config)

    report = check_training(
        config, arguments.data_dir, arguments.train_batches, arguments.val_batches
    )
    for name, value in report.items():
        print(f"{name:34s} {value:.4f}")


# the guard is required: on Windows every DataLoader worker imports this module
if __name__ == "__main__":
    main()