from dataclasses import replace

import pytest
import torch
from torch.utils.data import DataLoader

import lewm.fit
from lewm.sampling import ResumableRandomSampler
from lewm.train import train
from test_data_pipeline import make_config

SIZE, EPOCHS = 20, 4


def make_loader(num_workers: int, persistent: bool, resumable: bool) -> DataLoader:
    """A training loader like in build_loaders, over the numbers 0..SIZE-1."""
    generator = torch.Generator().manual_seed(7)
    torch.randperm(SIZE, generator=generator)  # stands for drawing the split
    data = list(range(SIZE))
    settings = {
        "batch_size": 3,
        "drop_last": True,
        "generator": generator,
        "num_workers": num_workers,
        "persistent_workers": persistent,
    }
    if not resumable:
        return DataLoader(data, shuffle=True, **settings)
    sampler = ResumableRandomSampler(
        data, generator, seed_every_epoch=not (persistent and num_workers > 0)
    )
    return DataLoader(data, sampler=sampler, **settings)


def epoch_order(loader: DataLoader) -> list[int]:
    return [value for batch in loader for value in batch.tolist()]


@pytest.mark.parametrize("num_workers, persistent", [(0, False), (1, True), (1, False)])
def test_order_is_that_of_shuffle_true_also_after_skipping(num_workers, persistent):
    plain = make_loader(num_workers, persistent, resumable=False)
    expected = [epoch_order(plain) for _ in range(EPOCHS)]
    assert expected[0] != expected[1]

    uninterrupted = make_loader(num_workers, persistent, resumable=True)
    assert [epoch_order(uninterrupted) for _ in range(EPOCHS)] == expected

    resumed = make_loader(num_workers, persistent, resumable=True)
    resumed.sampler.skip_epochs(2)
    assert [epoch_order(resumed) for _ in range(2)] == expected[2:]


def test_sampler_rejects_negative_epochs():
    sampler = ResumableRandomSampler([0, 1], torch.Generator(), seed_every_epoch=True)
    with pytest.raises(ValueError):
        sampler.skip_epochs(-1)


class Crash(Exception):
    pass


def test_training_resumed_after_a_crash_equals_an_uninterrupted_run(tmp_path, monkeypatch):
    base = make_config(tmp_path)
    base = replace(base, training=replace(base.training, num_epochs=2))

    def run(name):
        torch.manual_seed(0)
        return train(replace(base, output_dir=str(tmp_path / name), subdir=""), tmp_path)

    straight = run("straight")

    # the same run, dying when the second epoch starts
    real_train_epoch = lewm.fit.train_epoch
    calls = []

    def crashing_train_epoch(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise Crash
        return real_train_epoch(*args, **kwargs)

    monkeypatch.setattr(lewm.fit, "train_epoch", crashing_train_epoch)
    with pytest.raises(Crash):
        run("resumed")
    monkeypatch.setattr(lewm.fit, "train_epoch", real_train_epoch)

    resumed = run("resumed")

    assert len(resumed.validation_history) == 1  # only the second epoch
    for name, value in straight.model.state_dict().items():
        assert torch.equal(value, resumed.model.state_dict()[name]), name