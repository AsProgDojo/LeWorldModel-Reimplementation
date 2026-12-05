import torch
from torch.utils.data import RandomSampler

# Our own addition for resuming (the original does not restore the training
# order after a restart). An uninterrupted run shuffles exactly like
# DataLoader(shuffle=True, generator=generator).


class ResumableRandomSampler(RandomSampler):
    """
    The sampler that `shuffle=True` creates, which can also skip the epochs
    that are already trained, by drawing their random numbers again.

    `seed_every_epoch`: besides the shuffling, the DataLoader draws one seed
    from the same generator every time it creates an iterator. With persistent
    workers that happens once per process, otherwise once per epoch.
    """

    def __init__(self, data_source, generator: torch.Generator, seed_every_epoch: bool):
        super().__init__(data_source, generator=generator)
        self.seed_every_epoch = seed_every_epoch
        self._epochs_to_skip = 0

    def skip_epochs(self, epochs: int) -> None:
        """Takes effect when the next epoch starts."""
        if epochs < 0:
            raise ValueError("epochs must not be negative")
        self._epochs_to_skip = epochs

    def __iter__(self):
        # this runs on the first index request, so after the DataLoader has
        # drawn its seed for the new iterator
        skip, self._epochs_to_skip = self._epochs_to_skip, 0
        for _ in range(skip):
            for _ in super().__iter__():  # one whole epoch of shuffling
                pass
            if self.seed_every_epoch:
                torch.empty((), dtype=torch.int64).random_(generator=self.generator)
        yield from super().__iter__()


def skip_completed_epochs(loader, epochs: int) -> None:
    """Moves a training loader to where it was after `epochs` epochs."""
    sampler = getattr(loader, "sampler", None)
    if isinstance(sampler, ResumableRandomSampler):
        sampler.skip_epochs(epochs)