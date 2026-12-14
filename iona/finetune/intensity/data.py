"""Prosit fragment-intensity data: the ion ladder, input processor, dataset and prior.

Data are the Prosit 2020 HCD splits (figshare article 12937092), converted once
by ``scripts/convert_prosit_hdf5.py`` into memory-mapped ``.npy`` arrays.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import FeatureExtractionMixin

from iona.chemistry import PROSIT_RESIDUE_MASSES, PROTON_MASS, WATER_MASS
from iona.configuration_iona import IonaIntensityPredictionConfig

SPLITS = ("train", "val", "holdout")


def prosit_fragment_ladder(
    sequence_integer: torch.Tensor,
    precursor_charge: torch.Tensor,
    max_fragment_charge: int = 3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Theoretical b/y fragment m/z in Prosit's flat slot layout.

    Slot ``6 * i + 3 * s + (z - 1)`` holds ion number ``i + 1`` of series ``s``
    (0 = y, 1 = b) at fragment charge ``z``. An ion is possible when its number
    is below the peptide length and ``z`` does not exceed the precursor charge.
    Returns ``(mz, valid, peptide_length)``; impossible slots have m/z 0.
    """
    sequence = sequence_integer.long()
    batch_size, max_length = sequence.shape
    residue_masses = torch.tensor(
        PROSIT_RESIDUE_MASSES, dtype=torch.float64, device=sequence.device
    )
    length = (sequence > 0).sum(dim=-1)
    prefix = residue_masses[sequence].cumsum(dim=-1)
    total = prefix.gather(1, (length - 1).clamp_min(0).unsqueeze(-1))
    ion_number = torch.arange(1, max_length, device=sequence.device)
    b_neutral = prefix[:, :-1]
    y_index = (length.unsqueeze(-1) - 1 - ion_number).clamp_min(0)
    y_neutral = total - prefix.gather(1, y_index) + WATER_MASS
    neutral = torch.stack([y_neutral, b_neutral], dim=-1).unsqueeze(-1)
    charge = torch.arange(1, max_fragment_charge + 1, device=sequence.device)
    mz = (neutral + charge * PROTON_MASS) / charge
    valid = (ion_number[None, :, None, None] < length[:, None, None, None]) & (
        charge <= precursor_charge.long()[:, None, None, None]
    )
    valid = valid.expand_as(mz).reshape(batch_size, -1)
    mz = mz.reshape(batch_size, -1).masked_fill(~valid, 0.0)
    return mz.float(), valid, length


class IonaIntensityProcessor(FeatureExtractionMixin):
    """Turn Prosit rows into prior-weighted theoretical ion lists for the encoder.

    Iona tokens carry no m/z, so a ladder of identical intensities would make
    every hidden state identical. Each possible ion therefore enters with the
    training-set mean intensity for its (precursor charge, peptide length, slot)
    cell, and only possible ions are kept, packed to the front of each row.

    The prior is part of the trained model's input contract, so it is stored in
    ``preprocessor_config.json`` and saved with every checkpoint.
    """

    model_input_names = [
        "mz",
        "log_intensity",
        "attention_mask",
        "ion_slots",
        "precursor_charge",
        "peptide_length",
        "collision_energy",
    ]

    def __init__(self, intensity_prior, max_fragment_charge: int = 3, **kwargs):
        # Round once here so a reloaded processor reproduces training inputs exactly
        # and the JSON stays compact.
        prior = np.round(np.asarray(intensity_prior, dtype=np.float64), 6)
        if prior.ndim != 3:
            raise ValueError("intensity_prior must be (precursor charge, length, slot)")
        if prior.shape[2] != (prior.shape[1] - 1) * 2 * max_fragment_charge:
            raise ValueError("intensity_prior slot count does not match Prosit's layout")
        super().__init__(intensity_prior=prior, max_fragment_charge=max_fragment_charge, **kwargs)
        self.intensity_prior = prior
        self.max_fragment_charge = max_fragment_charge

    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
        if not features:
            raise ValueError("features must not be empty")
        sequence = torch.stack(
            [torch.as_tensor(feature["sequence_integer"]) for feature in features]
        ).long()
        charge = torch.as_tensor([int(feature["precursor_charge"]) for feature in features])
        mz, valid, length = prosit_fragment_ladder(sequence, charge, self.max_fragment_charge)
        prior = torch.from_numpy(self.intensity_prior).float()[charge - 1, length - 1]
        log_intensity = torch.log1p(prior.masked_fill(~valid, 0.0))
        log_intensity = log_intensity / log_intensity.amax(dim=-1, keepdim=True).clamp_min(1e-8)
        counts = valid.sum(dim=-1)
        order = torch.argsort((~valid).to(torch.int8), dim=-1, stable=True)
        ion_slots = order[:, : max(int(counts.max()), 1)]
        batch = {
            "mz": mz.gather(1, ion_slots),
            "log_intensity": log_intensity.gather(1, ion_slots),
            "attention_mask": (torch.arange(ion_slots.shape[1]) < counts.unsqueeze(-1)).long(),
            "ion_slots": ion_slots,
            "precursor_charge": charge,
            "peptide_length": length,
            "collision_energy": torch.as_tensor(
                [float(feature["collision_energy"]) for feature in features]
            ),
        }
        if "labels" in features[0]:
            labels = torch.stack(
                [torch.as_tensor(feature["labels"], dtype=torch.float32) for feature in features]
            )
            batch["labels"] = labels.masked_fill(~valid, -1.0)
        return batch


class PrositIntensityDataset(Dataset):
    """Memory-mapped Prosit split, optionally restricted to a row subset."""

    def __init__(self, directory: Path | str, indices: np.ndarray | None = None):
        directory = Path(directory)
        self.sequence_integer = np.load(directory / "sequence_integer.npy", mmap_mode="r")
        self.precursor_charge = np.load(directory / "precursor_charge.npy", mmap_mode="r")
        self.collision_energy = np.load(directory / "collision_energy.npy", mmap_mode="r")
        self.intensities = np.load(directory / "intensities.npy", mmap_mode="r")
        self.indices = np.arange(len(self.intensities)) if indices is None else np.sort(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def ion_counts(self) -> list[int]:
        """Possible b/y ions per spectrum: the encoder's sequence length."""
        length = (self.sequence_integer[self.indices] > 0).sum(axis=1)
        charge = np.minimum(self.precursor_charge[self.indices], 3)
        return ((length - 1) * 2 * charge).tolist()

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return self.__getitems__([index])[0]

    def __getitems__(self, indices: list[int]) -> list[dict[str, torch.Tensor]]:
        # Read whole batches in row order; memory-mapped fancy indexing is one
        # pass over the pages instead of one seek per spectrum.
        rows = self.indices[np.asarray(indices)]
        order = np.argsort(rows)
        sorted_rows = rows[order]
        batch = {
            "sequence_integer": torch.from_numpy(
                self.sequence_integer[sorted_rows].astype(np.int64)
            ),
            "precursor_charge": torch.from_numpy(
                self.precursor_charge[sorted_rows].astype(np.int64)
            ),
            "collision_energy": torch.from_numpy(self.collision_energy[sorted_rows].copy()),
            "labels": torch.from_numpy(self.intensities[sorted_rows].copy()),
        }
        restore = np.empty_like(order)
        restore[order] = np.arange(len(order))
        return [{name: values[i] for name, values in batch.items()} for i in restore]

    def subset(self, n_rows: int | None, seed: int) -> PrositIntensityDataset:
        """Return a seeded random subset of at most ``n_rows`` spectra."""
        if n_rows is None or n_rows >= len(self):
            return self
        chosen = np.random.default_rng(seed).choice(self.indices, n_rows, replace=False)
        subset = object.__new__(PrositIntensityDataset)
        subset.__dict__.update(self.__dict__)
        subset.indices = np.sort(chosen)
        return subset

    def shard(self, index: int, count: int) -> PrositIntensityDataset:
        """Return every ``count``-th spectrum starting at ``index``."""
        if count == 1:
            return self
        shard = object.__new__(PrositIntensityDataset)
        shard.__dict__.update(self.__dict__)
        shard.indices = self.indices[index::count]
        return shard


def fit_intensity_prior(
    dataset: PrositIntensityDataset,
    config: IonaIntensityPredictionConfig,
    *,
    batch_size: int = 65_536,
) -> torch.Tensor:
    """Mean max-normalized intensity per (precursor charge, peptide length, slot).

    Cells never seen in ``dataset`` fall back to the (charge, slot) mean, then
    to the slot mean, so every possible ion gets a finite prior.
    """
    shape = (config.max_precursor_charge, config.max_sequence_length, config.num_ion_slots)
    sums = np.zeros(shape)
    counts = np.zeros(shape)
    for start in range(0, len(dataset), batch_size):
        rows = dataset.indices[start : start + batch_size]
        intensities = dataset.intensities[rows].astype(np.float64)
        charge = dataset.precursor_charge[rows].astype(np.int64) - 1
        length = (dataset.sequence_integer[rows] > 0).sum(axis=1) - 1
        scored = intensities >= 0
        peak = np.where(scored, intensities, 0.0).max(axis=1, keepdims=True)
        keep = peak[:, 0] > 0
        normalized = np.where(scored, intensities, 0.0) / np.maximum(peak, 1e-12)
        np.add.at(sums, (charge[keep], length[keep]), normalized[keep])
        np.add.at(counts, (charge[keep], length[keep]), scored[keep])
    prior = sums / np.maximum(counts, 1)
    by_charge = sums.sum(axis=1) / np.maximum(counts.sum(axis=1), 1)
    by_slot = sums.sum(axis=(0, 1)) / np.maximum(counts.sum(axis=(0, 1)), 1)
    prior = np.where(counts > 0, prior, by_charge[:, None, :])
    prior = np.where(counts.sum(axis=1, keepdims=True) > 0, prior, by_slot)
    return torch.from_numpy(prior).float()
