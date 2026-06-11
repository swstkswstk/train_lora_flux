"""Logging utilities: console logger + TensorBoard/CSV metric logger.

The ``MetricLogger`` is a thin facade so the trainer can call ``log(...)`` once
and have the values fan out to TensorBoard and/or a CSV file depending on the
config. Only rank-0 should construct a real logger; other ranks get a no-op.
"""

from __future__ import annotations

import csv
import logging
import os
import sys
from typing import Dict, Optional

logger = logging.getLogger("flux_lora")


def get_logger(name: str = "flux_lora", level: int = logging.INFO) -> logging.Logger:
    lg = logging.getLogger(name)
    if not lg.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                              datefmt="%H:%M:%S")
        )
        lg.addHandler(handler)
        lg.setLevel(level)
        lg.propagate = False
    return lg


class MetricLogger:
    """Fan-out metric logger for TensorBoard + CSV.

    Parameters
    ----------
    log_dir: directory where ``tensorboard/`` and ``metrics.csv`` are written.
    use_tensorboard / use_csv: toggles for each sink.
    is_main_process: when False every method is a no-op (multi-GPU safety).
    """

    def __init__(
        self,
        log_dir: str,
        use_tensorboard: bool = True,
        use_csv: bool = True,
        is_main_process: bool = True,
    ):
        self.is_main_process = is_main_process
        self.use_tensorboard = use_tensorboard and is_main_process
        self.use_csv = use_csv and is_main_process
        self.writer = None
        self._csv_path: Optional[str] = None
        self._csv_fieldnames: list[str] = []

        if not is_main_process:
            return

        os.makedirs(log_dir, exist_ok=True)

        if self.use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter

                self.writer = SummaryWriter(os.path.join(log_dir, "tensorboard"))
            except Exception as exc:  # pragma: no cover - optional dep
                logger.warning("TensorBoard unavailable (%s); disabling.", exc)
                self.use_tensorboard = False

        if self.use_csv:
            self._csv_path = os.path.join(log_dir, "metrics.csv")

    def log(self, metrics: Dict[str, float], step: int) -> None:
        if not self.is_main_process or not metrics:
            return

        if self.use_tensorboard and self.writer is not None:
            for key, value in metrics.items():
                if value is None:
                    continue
                self.writer.add_scalar(key, value, step)

        if self.use_csv and self._csv_path is not None:
            self._append_csv({"step": step, **metrics})

    def log_image(self, tag: str, image, step: int) -> None:
        """Log a PIL image (HWC) to TensorBoard."""
        if not self.use_tensorboard or self.writer is None:
            return
        try:
            import numpy as np

            arr = np.asarray(image)
            self.writer.add_image(tag, arr, step, dataformats="HWC")
        except Exception as exc:  # pragma: no cover
            logger.debug("Failed to log image '%s': %s", tag, exc)

    def _append_csv(self, row: Dict[str, float]) -> None:
        # Keep a stable, growing header so the CSV stays well formed even as
        # new metric keys appear over the course of training.
        new_keys = [k for k in row if k not in self._csv_fieldnames]
        if new_keys:
            self._rewrite_csv_with_new_header(new_keys, row)
            return
        with open(self._csv_path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=self._csv_fieldnames).writerow(row)

    def _rewrite_csv_with_new_header(self, new_keys, row) -> None:
        existing_rows = []
        if os.path.exists(self._csv_path):
            with open(self._csv_path, "r", newline="", encoding="utf-8") as f:
                existing_rows = list(csv.DictReader(f))
        self._csv_fieldnames.extend(new_keys)
        with open(self._csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self._csv_fieldnames)
            writer.writeheader()
            for r in existing_rows:
                writer.writerow(r)
            writer.writerow(row)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.flush()
            self.writer.close()
