"""Deterministic, resumable batches from a fixed training split."""

import torch


class EpochBatches:
    def __init__(self, size, batch_size, seed):
        if size < 1 or batch_size < 1:
            raise ValueError("Training needs a nonempty split and a positive batch size.")
        self.size = size
        self.batch_size = batch_size
        self.seed = seed
        # Round up so an incomplete final batch still counts as a step.
        self.steps_per_epoch = (size + batch_size - 1) // batch_size
        self.epoch = -1
        self.order = None

    def __getitem__(self, step):
        # Convert the global step into an epoch and a batch index within it.
        epoch, offset = divmod(step, self.steps_per_epoch)
        if epoch != self.epoch:
            # Rebuild the same shuffle from the epoch number when resuming.
            rng = torch.Generator().manual_seed(self.seed + epoch)
            # Shuffle dataset indices so each appears once per epoch.
            self.order = torch.randperm(self.size, generator=rng)
            self.epoch = epoch
        # Take this batch's contiguous slice of the shuffled index list.
        start = offset * self.batch_size
        return self.order[start:start + self.batch_size]

    def seen(self, steps):
        # Full epochs contribute the whole split. A partial epoch adds full batches so far.
        epochs, batches = divmod(steps, self.steps_per_epoch)
        return epochs * self.size + batches * self.batch_size


class ReplacementBatches:
    steps_per_epoch = None

    def __init__(self, size, batch_size, seed):
        if size < 1 or batch_size < 1:
            raise ValueError("Training needs a nonempty split and a positive batch size.")
        self.size = size
        self.batch_size = batch_size
        self.seed = seed

    def __getitem__(self, step):
        # A step always yields the same draws, even when resumed mid-run.
        rng = torch.Generator().manual_seed(self.seed + step)
        # Draw indices independently. The same image can appear twice.
        return torch.randint(self.size, (self.batch_size,), generator=rng)

    def seen(self, steps):
        # Each step yields a full batch even when indices repeat.
        return steps * self.batch_size
