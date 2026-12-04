import pickle

import h5py
import hdf5plugin
import numpy as np
import pytest
import torch

from lewm.dataset import HDF5WindowDataset

KEYS = ["pixels", "action", "proprio"]


def write_synthetic_h5(path, lengths=(10, 4, 7), image_size=8, compress=False):
    """
    A file in the layout of the released datasets in which every value tells
    which raw step it came from (g = row index over all episodes):
      pixels[g]  = a frame filled with g
      action[g]  = (g, g + 0.5), NaN in the last step of every episode
      proprio[g] = (g, 2g, 3g)
    """
    lengths = np.asarray(lengths, dtype=np.int32)
    offsets = np.cumsum(lengths) - lengths
    steps = np.arange(lengths.sum())

    pixels = np.broadcast_to(
        (steps % 256).astype(np.uint8)[:, None, None, None],
        (len(steps), image_size, image_size, 3),
    ).copy()
    action = np.stack([steps, steps + 0.5], axis=1).astype(np.float32)
    action[offsets + lengths - 1] = np.nan
    proprio = np.outer(steps, [1.0, 2.0, 3.0]).astype(np.float32)

    with h5py.File(path, "w") as file:
        file.create_dataset("ep_len", data=lengths)
        file.create_dataset("ep_offset", data=offsets.astype(np.int64))
        options = hdf5plugin.Blosc() if compress else {}
        file.create_dataset("pixels", data=pixels, **options)
        file.create_dataset("action", data=action)
        file.create_dataset("proprio", data=proprio)
    return path


def make_dataset(tmp_path, num_steps=3, frameskip=2, **kwargs):
    path = tmp_path / "synthetic.h5"
    if not path.exists():
        write_synthetic_h5(path)
    kwargs.setdefault("keys_to_cache", ["action", "proprio"])
    return HDF5WindowDataset(path, num_steps, frameskip, KEYS, **kwargs)


def test_windows_start_at_every_raw_step_that_fits(tmp_path):
    dataset = make_dataset(tmp_path)  # span 6; episodes of 10, 4 and 7 steps

    assert dataset.windows == [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (2, 0), (2, 1)]
    assert len(dataset) == 7


def test_sample_shapes_and_types(tmp_path):
    sample = make_dataset(tmp_path)[0]

    assert sample["pixels"].shape == (3, 8, 8, 3)
    assert sample["pixels"].dtype == torch.uint8
    assert sample["action"].shape == (3, 4)  # (num_steps, frameskip * action_dim)
    assert sample["proprio"].shape == (3, 3)


def test_frames_and_actions_are_aligned(tmp_path):
    sample = make_dataset(tmp_path)[1]  # episode 0, raw steps 1..6

    assert sample["pixels"][:, 0, 0, 0].tolist() == [1, 3, 5]
    assert sample["proprio"][:, 0].tolist() == [1.0, 3.0, 5.0]
    # frame i is followed by the frameskip raw actions that lead to frame i + 1
    assert sample["action"][0].tolist() == [1.0, 1.5, 2.0, 2.5]
    assert sample["action"][1].tolist() == [3.0, 3.5, 4.0, 4.5]
    assert sample["action"][2].tolist() == [5.0, 5.5, 6.0, 6.5]


def test_windows_never_cross_episode_borders(tmp_path):
    dataset = make_dataset(tmp_path)
    borders = [(0, 10), (10, 14), (14, 21)]

    for index, (episode, _) in enumerate(dataset.windows):
        first, end = borders[episode]
        frames = dataset[index]["pixels"][:, 0, 0, 0]
        assert frames.min() >= first and frames.max() < end


def test_nan_actions_at_the_episode_end_are_kept(tmp_path):
    dataset = make_dataset(tmp_path)

    last_window_of_episode_0 = dataset[4]  # raw steps 4..9, step 9 is the last

    assert torch.isnan(last_window_of_episode_0["action"][-1, -2:]).all()
    assert not torch.isnan(last_window_of_episode_0["action"][:-1]).any()


def test_cached_and_uncached_columns_give_the_same_samples(tmp_path):
    cached = make_dataset(tmp_path)
    uncached = make_dataset(tmp_path, keys_to_cache=[])

    for index in range(len(cached)):
        a, b = cached[index], uncached[index]
        for key in KEYS:
            assert torch.equal(a[key].nan_to_num(-1), b[key].nan_to_num(-1)), key


def test_transform_sees_one_action_row_per_raw_step(tmp_path):
    seen = {}

    def spy(sample):
        seen.update({key: tuple(value.shape) for key, value in sample.items()})
        return sample

    sample = make_dataset(tmp_path, transform=spy)[0]

    assert seen["action"] == (6, 2)  # before grouping
    assert sample["action"].shape == (3, 4)  # grouped afterwards


def test_column_data_and_dim(tmp_path):
    dataset = make_dataset(tmp_path, keys_to_cache=["action"])

    assert dataset.column_dim("action") == 2  # one raw action, not times frameskip
    assert dataset.column_dim("proprio") == 3
    assert dataset.column_data("action").shape == (21, 2)
    assert dataset.column_data("proprio").shape == (21, 3)


def test_dataset_can_be_pickled_after_reading(tmp_path):
    dataset = make_dataset(tmp_path)
    expected = dataset[2]["pixels"]  # opens the file

    copy = pickle.loads(pickle.dumps(dataset))

    assert torch.equal(copy[2]["pixels"], expected)


def test_compressed_columns_can_be_read(tmp_path):
    write_synthetic_h5(tmp_path / "synthetic.h5", compress=True)

    sample = make_dataset(tmp_path)[1]

    assert sample["pixels"][:, 0, 0, 0].tolist() == [1, 3, 5]


def test_missing_file_and_missing_column_are_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        HDF5WindowDataset(tmp_path / "nothing.h5", 3, 2, KEYS)

    path = write_synthetic_h5(tmp_path / "synthetic.h5")
    with pytest.raises(KeyError, match="state"):
        HDF5WindowDataset(path, 3, 2, ["pixels", "state"])