from dataclasses import replace
from pathlib import Path

import torch
import torch.nn as nn

from lewm.builders import build_model, build_sigreg, run_directory, wandb_settings
from lewm.config import load_config
from lewm.smoke import ACTION_DIM, make_fake_batches


def smoke_config():
    return load_config("configs/smoke.yaml")


def test_built_model_encodes_a_batch_with_the_configured_sizes():
    config = smoke_config()
    batch = make_fake_batches(
        1, 3, seed=0, image_size=config.model.image_size, num_frames=config.data.num_steps
    )[0]

    model = build_model(config, action_dim=ACTION_DIM)
    out = model.encode(batch)

    frames = config.data.num_steps
    assert out["emb"].shape == (3, frames, config.model.embed_dim)
    assert out["act_emb"].shape == (3, frames, config.model.embed_dim)


def test_predictor_frames_follow_the_history_size():
    config = smoke_config()
    config = replace(config, data=replace(config.data, history_size=2))

    model = build_model(config, action_dim=ACTION_DIM)

    assert model.predictor.pos_embedding.shape == (1, 2, config.model.embed_dim)


def test_action_encoder_input_is_frameskip_times_action_dim():
    # the released PushT checkpoint: action_dim 2 * frameskip 5 = 10
    config = load_config("configs/base.yaml")

    model = build_model(config, action_dim=2)

    assert model.action_encoder.patch_embed.in_channels == 10
    assert model.action_encoder.patch_embed.out_channels == config.model.action_smoothed_dim


def test_projectors_use_batch_norm():
    model = build_model(smoke_config(), action_dim=ACTION_DIM)

    for head in (model.projector, model.pred_proj):
        assert any(isinstance(module, nn.BatchNorm1d) for module in head.modules())


def test_released_size_model_has_the_same_number_of_tensors_as_the_checkpoint():
    # 303 tensors: the number reported for the released checkpoint (third-party note,
    # see CLAUDE.md 7.5). BatchNorm running statistics are part of the state dict.
    model = build_model(load_config("configs/base.yaml"), action_dim=2)

    assert len(model.state_dict()) == 303


def test_sigreg_uses_the_configured_sizes():
    config = replace(smoke_config(), loss=replace(smoke_config().loss, sigreg_knots=9,
                                                  sigreg_num_projections=16))

    sigreg = build_sigreg(config.loss)

    assert sigreg.evaluation_points.shape == (9,)
    assert sigreg.num_projections == 16


def test_run_directory_joins_output_dir_and_subdir():
    config = smoke_config()

    assert run_directory(replace(config, output_dir="runs", subdir="")) == Path("runs")
    assert run_directory(replace(config, output_dir="runs", subdir="7")) == Path("runs") / "7"


def test_wandb_settings_follow_the_launcher_config():
    config = smoke_config()
    assert wandb_settings(config) is None  # disabled by default

    enabled = replace(config.wandb, enabled=True, entity="my-team", project="p")
    settings = wandb_settings(replace(config, wandb=enabled, output_model_name="lewm", subdir="12"))
    assert settings == {"entity": "my-team", "project": "p", "name": "lewm", "run_id": "12"}

    # wandb needs a run id, so an empty subdir falls back to the model name
    settings = wandb_settings(replace(config, wandb=enabled, output_model_name="lewm"))
    assert settings["run_id"] == "lewm"


def test_building_twice_gives_independent_models():
    config = smoke_config()
    first = build_model(config, action_dim=ACTION_DIM)
    second = build_model(config, action_dim=ACTION_DIM)

    assert first is not second
    assert not torch.equal(
        first.predictor.pos_embedding, second.predictor.pos_embedding
    )