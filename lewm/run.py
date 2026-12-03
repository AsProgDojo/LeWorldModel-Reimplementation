from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from lewm.builders import build_model, build_sigreg, run_directory, wandb_settings
from lewm.config import Config
from lewm.fit import fit
from lewm.losses.sigreg import SIGReg
from lewm.loggers import build_logger
from lewm.models.jepa import JEPA
from lewm.optimization import build_optimizer
from lewm.scheduler import build_scheduler


@dataclass
class TrainingResult:
    model: JEPA
    sigreg: SIGReg
    validation_history: list[dict[str, float]]
    run_dir: Path


def run_training(
        config: Config,
        train_loader: Iterable[dict[str, torch.Tensor]],
        val_loader: Iterable[dict[str, torch.Tensor]],
        action_dim: int,
        logger=None,
) -> TrainingResult:
    """
    Builds everything from `config` and trains. The scheduler length is
    num_epochs * len(train_loader) (the original uses Lightning's
    estimated_stepping_batches, the same number). Seeding is up to the caller:
    like the original, nothing is seeded globally here.

    Without `logger`, a logger is created from the config (metrics.jsonl in the
    run directory, plus wandb if enabled) and closed afterwards. A logger passed
    in is used as is and is not closed.
    """
    t = config.training
    run_dir = run_directory(config)

    model = build_model(config, action_dim)
    sigreg = build_sigreg(config.loss)
    optimizer = build_optimizer(model, t.learning_rate, t.weight_decay)
    scheduler = build_scheduler(
        optimizer,
        total_steps=t.num_epochs * len(train_loader),
        warmup_fraction=t.warmup_fraction,
        warmup_start_lr=t.warmup_start_lr,
        eta_min=t.eta_min,
    )

    hyperparameters = asdict(config)
    own_logger = logger is None
    if own_logger:
        logger = build_logger(run_dir, hyperparameters, wandb_settings(config))
    try:
        validation_history = fit(
            model, sigreg, optimizer, scheduler, train_loader, val_loader,
            num_epochs=t.num_epochs,
            history_size=config.data.history_size,
            num_preds=config.data.num_preds,
            sigreg_weight=config.loss.sigreg_weight,
            gradient_clip_val=t.gradient_clip_val,
            precision=t.precision,
            device=t.device,
            run_dir=run_dir,
            run_name=config.output_model_name,
            config=hyperparameters,
            checkpoint_interval=t.checkpoint_interval,
            logger=logger,
            sanity_val_batches=t.sanity_val_batches,
        )
    finally:
        if own_logger:
            logger.close()

    return TrainingResult(model, sigreg, validation_history, run_dir)