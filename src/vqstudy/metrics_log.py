"""Per-step training metrics written to CSV."""

import csv
from dataclasses import astuple, dataclass, fields
from pathlib import Path
from types import TracebackType
from typing import IO, Self

NOT_AVAILABLE = ""


@dataclass(frozen=True)
class StepMetrics:
    """One logged row. Counts and usage cover every step since the previous row.

    ``encoder_to_code`` and ``code_to_encoder`` are computed on the last batch of
    that window and are ``None`` for codebook-free quantisers. ``seconds`` is
    the wall-clock time of training since step 0, evaluation excluded.
    """

    step: int
    recon_mse: float
    quantizer_loss: float
    perplexity: float
    usage: float
    dead_codes: int
    encoder_to_code: float | None
    code_to_encoder: float | None
    seconds: float


COLUMNS = tuple(field.name for field in fields(StepMetrics))


class MetricsWriter:
    """Context manager that appends :class:`StepMetrics` rows to a CSV file."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._file: IO[str] | None = None

    def __enter__(self) -> Self:
        self._file = self.path.open("w", newline="")
        csv.writer(self._file).writerow(COLUMNS)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._file is not None:
            self._file.close()

    def write(self, metrics: StepMetrics) -> None:
        if self._file is None:
            raise RuntimeError("writer is not open")
        row = [NOT_AVAILABLE if value is None else value for value in astuple(metrics)]
        csv.writer(self._file).writerow(row)
        self._file.flush()
