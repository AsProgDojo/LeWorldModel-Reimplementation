import argparse
import tempfile
from dataclasses import replace
from pathlib import Path

import torch

from lewm.config import Config, load_config
from lewm.engine import move_to_device, validate
from lewm.models.jepa import JEPA
from lewm.run import run_training

# Our own debugging setup (not from the reference): a toy world. The model and
# training settings come from configs/smoke.yaml.
ACTION_DIM = 2
SQUARE_RADIUS = 3
STEP_SIZE = 3.0
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "smoke.yaml"


def make_fake_batches(
        num_batches: int,
        batch_size: int,
        seed: int,
        image_size: int,
        num_frames: int,
) -> list[dict[str, torch.Tensor]]:
    """
    A toy world: a bright square on a black image. The action at frame t is a
    2D velocity that moves the square between frame t and frame t+1, so the
    next frame is predictable from the current frame plus the action.
    pixels: (B, T, 3, S, S), action: (B, T, 2).
    """
    low, high = 4.0, image_size - 5.0
    generator = torch.Generator().manual_seed(seed)
    coords = torch.arange(image_size, dtype=torch.float32)
    batches = []
    for _ in range(num_batches):
        actions = torch.rand(batch_size, num_frames, ACTION_DIM, generator=generator) * 2 - 1
        position = low + (high - low) * torch.rand(batch_size, 2, generator=generator)
        positions = []
        for t in range(num_frames):
            positions.append(position)
            position = (position + STEP_SIZE * actions[:, t]).clamp(low, high)
        positions = torch.stack(positions, dim=1)  # (B, T, 2)

        near_x = (coords - positions[..., 0:1]).abs() <= SQUARE_RADIUS  # (B, T, S)
        near_y = (coords - positions[..., 1:2]).abs() <= SQUARE_RADIUS  # (B, T, S)
        square = (near_y.unsqueeze(-1) & near_x.unsqueeze(-2)).float()  # (B, T, S, S)
        pixels = square.unsqueeze(2).expand(-1, -1, 3, -1, -1).contiguous()
        batches.append({"pixels": pixels, "action": actions})
    return batches


class ListLogger:
    """Keeps every logged metric in memory."""

    def __init__(self):
        self.records = []

    def log(self, metrics: dict[str, float], step: int) -> None:
        self.records.append({"step": step, **metrics})

    def close(self) -> None:
        pass


def shuffle_actions(batches: list[dict[str, torch.Tensor]]) -> list[dict[str, torch.Tensor]]:
    """Gives every sample the actions of its neighbour in the batch."""
    return [{**batch, "action": batch["action"].roll(1, dims=0)} for batch in batches]


@torch.no_grad()
def embedding_std(
        model: JEPA, batches: list[dict[str, torch.Tensor]], device: torch.device
) -> torch.Tensor:
    """Per-dimension standard deviation of all encoded frames, shape (D,)."""
    model.eval()
    embeddings = []
    for batch in batches:
        batch = move_to_device(batch, device)
        embeddings.append(model.encode(batch)["emb"].flatten(0, 1).float())
    return torch.cat(embeddings).std(dim=0)


def mean_over(records: list[dict], key: str, steps: slice) -> float:
    values = [record[key] for record in records if key in record][steps]
    return sum(values) / len(values)


def run_smoke(config: Config, num_train_batches: int = 40) -> dict[str, float]:
    """Trains on the toy world with `run_training`; files go to config.output_dir."""
    num_frames = config.data.num_steps
    train_batches = make_fake_batches(
        num_train_batches, config.training.batch_size, config.seed,
        config.model.image_size, num_frames,
    )
    val_batches = make_fake_batches(
        4, config.training.batch_size, config.seed + 1,
        config.model.image_size, num_frames,
    )

    torch.manual_seed(config.seed)
    logger = ListLogger()
    result = run_training(config, train_batches, val_batches, ACTION_DIM, logger=logger)

    history, preds = config.data.history_size, config.data.num_preds
    weight, precision = config.loss.sigreg_weight, config.training.precision
    device = torch.device(config.training.device)
    real = validate(
        result.model, result.sigreg, val_batches, history, preds, weight, precision, device
    )
    shuffled = validate(
        result.model, result.sigreg, shuffle_actions(val_batches), history, preds,
        weight, precision, device,
    )
    std = embedding_std(result.model, val_batches, device)

    steps = [record for record in logger.records if "train/loss" in record]
    return {
        "first_loss": mean_over(steps, "train/loss", slice(0, 10)),
        "last_loss": mean_over(steps, "train/loss", slice(-10, None)),
        "first_pred_loss": mean_over(steps, "train/pred_loss", slice(0, 10)),
        "last_pred_loss": mean_over(steps, "train/pred_loss", slice(-10, None)),
        "val_pred_loss": real["pred_loss"],
        "val_pred_loss_shuffled_actions": shuffled["pred_loss"],
        "embedding_std_mean": std.mean().item(),
        "embedding_std_min": std.min().item(),
        "embedding_std_max": std.max().item(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke test of training on a toy world.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--device", default=None, help="default: cuda if available")
    parser.add_argument("--precision", default=None, choices=["32", "bf16"])
    parser.add_argument("--epochs", type=int, default=None)
    arguments = parser.parse_args()

    config = load_config(arguments.config)
    device = arguments.device or ("cuda" if torch.cuda.is_available() else "cpu")
    training = replace(config.training, device=device)
    if arguments.precision is not None:
        training = replace(training, precision=arguments.precision)
    if arguments.epochs is not None:
        training = replace(training, num_epochs=arguments.epochs)

    with tempfile.TemporaryDirectory() as output_dir:
        config = replace(config, training=training, output_dir=output_dir)
        results = run_smoke(config)
    for name, value in results.items():
        print(f"{name:34s} {value:.4f}")


if __name__ == "__main__":
    main()