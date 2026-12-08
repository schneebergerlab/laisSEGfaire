#!/usr/bin/env python3
"""Create coordinate-only FASTAs and per-accession BED files for IGV."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pyBigWig


CHROMOSOMES = ("Chr1", "Chr2", "Chr3", "Chr4", "Chr5")
FASTA_LINE_BASES = 60
BLOCK_LINES = 16_384
STATE_COLORS = {
    "ARM": "76,175,80",
    "PERI": "255,152,0",
    "CENT": "156,39,176",
    "5S": "33,150,243",
    "45S": "0,188,212",
    "NUMT": "244,67,54",
    "NUPT": "121,85,72",
}


def read_segments(path: Path) -> tuple[list[str], dict[str, list[list[str]]]]:
    by_accession: dict[str, list[list[str]]] = {}
    with path.open(newline="") as handle:
        for row in csv.reader(handle, delimiter="\t"):
            if len(row) < 5:
                raise ValueError(f"Expected five columns in {path}: {row}")
            accession, chromosome, start, end, state = row[:5]
            by_accession.setdefault(accession, []).append([chromosome, start, end, state])
    return list(by_accession), by_accession


def chromosome_lengths(data_dir: Path, accession: str) -> dict[str, int]:
    track = data_dir / f"{accession}.centromeric.smoothed.bw"
    with pyBigWig.open(str(track)) as bigwig:
        available = bigwig.chroms()
    missing = [chromosome for chromosome in CHROMOSOMES if chromosome not in available]
    if missing:
        raise ValueError(f"{track} lacks chromosomes: {', '.join(missing)}")
    return {chromosome: available[chromosome] for chromosome in CHROMOSOMES}


def write_dummy_fasta(path: Path, lengths: dict[str, int]) -> Path:
    index_path = Path(str(path) + ".fai")
    complete_line = b"N" * FASTA_LINE_BASES + b"\n"
    complete_block = complete_line * BLOCK_LINES
    with path.open("wb") as fasta, index_path.open("w") as index:
        for chromosome, length in lengths.items():
            fasta.write(f">{chromosome}\n".encode())
            sequence_offset = fasta.tell()
            full_lines, remainder = divmod(length, FASTA_LINE_BASES)
            full_blocks, remaining_lines = divmod(full_lines, BLOCK_LINES)
            for _ in range(full_blocks):
                fasta.write(complete_block)
            if remaining_lines:
                fasta.write(complete_line * remaining_lines)
            if remainder:
                fasta.write(b"N" * remainder + b"\n")
            index.write(
                f"{chromosome}\t{length}\t{sequence_offset}\t"
                f"{FASTA_LINE_BASES}\t{FASTA_LINE_BASES + 1}\n"
            )
    return index_path


def write_bed(path: Path, accession: str, rows: list[list[str]]) -> None:
    with path.open("w", newline="") as handle:
        handle.write(
            f'track name="{accession} two-step HSMM" '
            'description="ARM/PERI/CENT/5S/45S/NUMT/NUPT" itemRgb="On"\n'
        )
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        for chromosome, start, end, state in rows:
            color = STATE_COLORS.get(state, "128,128,128")
            writer.writerow([
                chromosome, start, end, state, 0, ".", start, end, color
            ])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--segments", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    accessions, segments = read_segments(args.segments)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for accession in accessions:
        lengths = chromosome_lengths(args.data_dir, accession)
        write_dummy_fasta(args.output_dir / f"{accession}.dummy.fa", lengths)
        write_bed(
            args.output_dir / f"{accession}.segments.bed",
            accession,
            segments[accession],
        )


if __name__ == "__main__":
    main()
