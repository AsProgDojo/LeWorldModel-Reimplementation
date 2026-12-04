from collections.abc import Callable, Sequence
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  (registers the compression filters HDF5 files may use)
import numpy as np
import torch
from torch.utils.data import Dataset


class HDF5WindowDataset(Dataset):
    """
    Training windows from one .h5 file, following HDF5Dataset of
    stable_worldmodel 0.1.1.

    File layout: one array per column, with all episodes concatenated along
    axis 0, plus `ep_len` and `ep_offset` (length and first row of each episode).

    One sample covers `num_steps * frameskip` raw steps inside one episode:
      - every column except "action" keeps every frameskip-th step -> (num_steps, ...)
      - "action" keeps all raw steps, grouped to (num_steps, frameskip * action_dim)
    A window starts at every raw step that leaves room for the whole span.

    Frames are returned as stored, (num_steps, H, W, 3). (The original permutes
    them to channels-first here; our preprocess_pixels does it instead.)
    """

    def __init__(
            self,
            path: str | Path,
            num_steps: int,
            frameskip: int,
            keys_to_load: Sequence[str],
            keys_to_cache: Sequence[str] = (),
            transform: Callable[[dict], dict] | None = None,
    ):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"Dataset file not found: {self.path}")

        self.num_steps = num_steps
        self.frameskip = frameskip
        self.span = num_steps * frameskip
        self.keys = list(keys_to_load)
        self.transform = transform
        self._file = None

        with self._open_file() as file:
            missing = [key for key in [*self.keys, "ep_len", "ep_offset"] if key not in file]
            if missing:
                raise KeyError(f"{self.path} has no column(s) {missing}; it has {list(file)}")
            self.lengths = file["ep_len"][:]
            self.offsets = file["ep_offset"][:]
            # whole columns held in memory
            self._cache = {key: file[key][:] for key in keys_to_cache}

        self.windows = [
            (episode, start)
            for episode, length in enumerate(self.lengths)
            if length >= self.span
            for start in range(length - self.span + 1)
        ]

    def _open_file(self) -> h5py.File:
        return h5py.File(self.path, "r", swmr=True, rdcc_nbytes=256 * 1024 * 1024)

    def _handle(self) -> h5py.File:
        # opened on first use, so that every DataLoader worker opens its own
        if self._file is None:
            self._file = self._open_file()
        return self._file

    def __getstate__(self) -> dict:
        # an open file cannot be sent to a worker process
        state = self.__dict__.copy()
        state["_file"] = None
        return state

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> dict:
        episode, start = self.windows[index]
        begin = self.offsets[episode] + start
        end = begin + self.span

        sample = {}
        for key in self.keys:
            source = self._cache if key in self._cache else self._handle()
            data = source[key][begin:end]
            if key != "action":
                data = data[:: self.frameskip]
            sample[key] = torch.from_numpy(data)

        if self.transform is not None:
            # applied while actions are still one row per raw step
            sample = self.transform(sample)
        if "action" in sample:
            sample["action"] = sample["action"].reshape(self.num_steps, -1)
        return sample

    def column_data(self, key: str) -> np.ndarray:
        """A whole column, all episodes."""
        if key in self._cache:
            return self._cache[key]
        return self._handle()[key][:]

    def column_dim(self, key: str) -> int:
        """Size of one raw step of a column (the action dim for "action")."""
        shape = self._handle()[key].shape
        return int(np.prod(shape[1:])) if len(shape) > 1 else 1