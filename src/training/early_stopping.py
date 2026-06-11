"""Validation-loss based early stopping."""

from __future__ import annotations

import logging

logger = logging.getLogger("flux_lora.early_stopping")


class EarlyStopping:
    """Stop training when validation loss stops improving.

    Parameters
    ----------
    patience: number of *evaluations* (not steps) without improvement allowed.
    min_delta: minimum decrease in loss to count as an improvement.
    """

    def __init__(self, patience: int = 5, min_delta: float = 1e-4, enabled: bool = True):
        self.patience = patience
        self.min_delta = min_delta
        self.enabled = enabled
        self.best_loss = float("inf")
        self.best_step = 0
        self.counter = 0
        self.should_stop = False

    def update(self, val_loss: float, step: int) -> bool:
        """Record a new validation loss. Returns True if training should stop."""
        if not self.enabled:
            return False

        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.best_step = step
            self.counter = 0
            logger.info("New best val_loss=%.5f at step %d.", val_loss, step)
        else:
            self.counter += 1
            logger.info(
                "No improvement (%d/%d). best=%.5f @ step %d, current=%.5f.",
                self.counter, self.patience, self.best_loss, self.best_step, val_loss,
            )
            if self.counter >= self.patience:
                self.should_stop = True
                logger.info("Early stopping triggered at step %d.", step)
        return self.should_stop

    def is_best(self, val_loss: float) -> bool:
        return val_loss <= self.best_loss
