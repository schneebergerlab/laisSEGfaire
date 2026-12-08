"""Generic BigWig loading and fixed-width binning."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd
import pyBigWig


@dataclass
class BinnedSequence:
    """One chromosome from one sample, represented by fixed-width bins."""

    sample: str
    chromosome: str
    length: int
    bins: pd.DataFrame

    @property
    def accession(self) -> str:
        """Backward-compatible alias for older callers."""

        return self.sample

    @property
    def coordinates(self) -> pd.DataFrame:
        return self.bins[["start", "end"]]


def _bin_values(
    bigwig: pyBigWig.pyBigWig,
    chromosome: str,
    length: int,
    n_bins: int,
) -> np.ndarray:
    values = bigwig.stats(chromosome, 0, length, nBins=n_bins, type="mean")
    return np.asarray(
        [np.nan if value is None else value for value in values], dtype=float
    )


def load_sample(
    sample: str,
    tracks: Mapping[str, str | Path],
    bin_size: int,
    chromosomes: Iterable[str] | None = None,
) -> list[BinnedSequence]:
    """Load arbitrary named BigWig tracks for one sample.

    The first track defines chromosome order and lengths. Every other track
    must contain the selected chromosomes at exactly the same lengths.
    """

    if not tracks:
        raise ValueError(f"{sample}: at least one track is required")
    if bin_size <= 0:
        raise ValueError("bin_size must be positive")

    paths = {name: Path(path) for name, path in tracks.items()}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing BigWig file(s): " + ", ".join(missing))

    handles = {name: pyBigWig.open(str(path)) for name, path in paths.items()}
    sequences: list[BinnedSequence] = []
    try:
        anchor_name = next(iter(handles))
        anchor_chromosomes = handles[anchor_name].chroms()
        selected = (
            list(anchor_chromosomes)
            if chromosomes is None
            else [str(chromosome) for chromosome in chromosomes]
        )
        if not selected:
            raise ValueError(f"{sample}: no chromosomes selected")

        for chromosome in selected:
            if chromosome not in anchor_chromosomes:
                raise ValueError(
                    f"{sample}: {chromosome} is absent from track {anchor_name}"
                )
            length = int(anchor_chromosomes[chromosome])
            for name, handle in handles.items():
                observed_length = handle.chroms().get(chromosome)
                if observed_length is None:
                    raise ValueError(f"{sample}: {chromosome} is absent from track {name}")
                if int(observed_length) != length:
                    raise ValueError(
                        f"{sample}: {name} has length {observed_length} for "
                        f"{chromosome}; expected {length}"
                    )

            starts = np.arange(0, length, bin_size, dtype=np.int64)
            ends = np.minimum(starts + bin_size, length)
            frame = pd.DataFrame({"start": starts, "end": ends})
            for name, handle in handles.items():
                frame[name] = _bin_values(handle, chromosome, length, len(starts))
            sequences.append(BinnedSequence(sample, chromosome, length, frame))
    finally:
        for handle in handles.values():
            handle.close()
    return sequences
