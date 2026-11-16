from pathlib import Path
import torch.nn as nn
from lewm.config import Config, LossConfig
from lewm.losses.sigreg import SIGReg
from lewm.models.action_encoder import ActionEncoder
from lewm.models.encoder import VisionTransformer
from lewm.models.jepa import JEPA
from lewm.models.predictor import ARPredictor
from lewm.models.projector import MLP


def build_model(config: Config, action_dim: int) -> JEPA:
    """
    `action_dim` is the size of one raw action, known only from the dataset.
    The action encoder sees `frameskip` raw actions grouped into one vector
    (the original sets action_encoder.input_dim = frameskip * action_dim).
    The predictor's num_frames is the history size (config/train/model/lewm.yaml).
    """
    m = config.model
    embed_dim = m.embed_dim

    return JEPA(
        encoder=VisionTransformer(
            image_size=m.image_size,
            patch_size=m.patch_size,
            hidden_size=embed_dim,
            depth=m.encoder_depth,
            num_heads=m.encoder_heads,
            mlp_dim=m.encoder_mlp_dim,
        ),
        predictor=ARPredictor(
            num_frames=config.data.history_size,
            depth=m.predictor_depth,
            heads=m.predictor_heads,
            mlp_dim=m.predictor_mlp_dim,
            input_dim=embed_dim,
            hidden_dim=embed_dim,
            output_dim=embed_dim,
            dim_head=m.predictor_dim_head,
            dropout=m.predictor_dropout,
            emb_dropout=m.predictor_emb_dropout,
        ),
        action_encoder=ActionEncoder(
            input_dim=config.data.frameskip * action_dim,
            smoothed_dim=m.action_smoothed_dim,
            emb_dim=embed_dim,
            mlp_scale=m.action_mlp_scale,
        ),
        projector=MLP(
            input_dim=embed_dim,
            hidden_dim=m.projector_hidden_dim,
            output_dim=embed_dim,
            norm_fn=nn.BatchNorm1d,
        ),
        pred_proj=MLP(
            input_dim=embed_dim,
            hidden_dim=m.projector_hidden_dim,
            output_dim=embed_dim,
            norm_fn=nn.BatchNorm1d,
        ),
    )


def build_sigreg(loss_config: LossConfig) -> SIGReg:
    return SIGReg(
        knots=loss_config.sigreg_knots,
        num_projections=loss_config.sigreg_num_projections,
    )


def run_directory(config: Config) -> Path:
    """Where this run writes its files: <output_dir>/<subdir> (subdir may be empty)."""
    return Path(config.output_dir) / config.subdir


def wandb_settings(config: Config) -> dict | None:
    """
    Arguments for WandbLogger, or None when wandb is disabled. Like the
    original's launcher config: name = output_model_name, id = subdir (we fall
    back to the name when subdir is empty, because wandb needs a run id).
    """
    if not config.wandb.enabled:
        return None
    return {
        "entity": config.wandb.entity,
        "project": config.wandb.project,
        "name": config.output_model_name,
        "run_id": config.subdir or config.output_model_name,
    }
