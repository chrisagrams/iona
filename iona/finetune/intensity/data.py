"""Prosit fragment-intensity data: the ion ladder, input processor, dataset and prior."""

from __future__ import annotations

import re

import datasets
import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import FeatureExtractionMixin

from iona.chemistry import PROSIT_RESIDUE_MASSES, PROTON_MASS, WATER_MASS
from iona.configuration_iona import IonaIntensityPredictionConfig
from iona.data import normalize_annotation
from iona.tokenization_iona import TOKEN_PATTERN

# Prosit's integer alphabet; 0 is padding and C is always carbamidomethylated.
PROSIT_ALPHABET = {residue: index for index, residue in enumerate("ACDEFGHIKLMNPQRSTVWY", 1)}
PROSIT_ALPHABET.update({"C[+57.021]": PROSIT_ALPHABET["C"], "M[+15.995]": 21})


def encode_peptide(peptide: str, max_length: int) -> list[int]:
    """Prosit integer encoding of one peptide; raises ValueError if the model cannot take it."""
    try:
        normalized = normalize_annotation(peptide.replace("M(ox)", "M[+15.995]"))
    except ValueError as error:
        raise ValueError(f"peptide {peptide!r}: {error}") from None
    tokens = re.findall(TOKEN_PATTERN, normalized)
    unsupported = sorted({token for token in tokens if token not in PROSIT_ALPHABET})
    if unsupported:
        raise ValueError(
            f"peptide {peptide!r}: {', '.join(unsupported)} not supported; "
            "only carbamidomethyl C and oxidized M are, as in Prosit"
        )
    if not 2 <= len(tokens) <= max_length:
        raise ValueError(f"peptide {peptide!r}: length {len(tokens)} is outside 2-{max_length}")
    return [PROSIT_ALPHABET[token] for token in tokens]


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


def encode_prosit_rows(batch: dict, max_length: int) -> dict[str, np.ndarray]:
    """Hub rows -> integer sequence, precursor charge, collision energy and intensities."""
    peptides, inverse = np.unique(batch["modified_sequence"], return_inverse=True)
    sequence_integer = np.zeros((len(peptides), max_length), dtype=np.int8)
    for row, peptide in enumerate(peptides):
        # The Hub spells unmodified termini as "[]-" and "-[]".
        match = re.match(r"^\[\]-(.*)-\[\]$", peptide)
        tokens = encode_peptide(match.group(1) if match else peptide, max_length)
        sequence_integer[row, : len(tokens)] = tokens
    return {
        "sequence_integer": sequence_integer[inverse.reshape(-1)],
        "precursor_charge": np.argmax(batch["precursor_charge_onehot"], axis=1) + 1,
        "collision_energy": batch["collision_energy_aligned_normed"],
        "intensities": batch["intensities_raw"],
    }


def load_prosit_splits(
    repo: str, config: IonaIntensityPredictionConfig
) -> dict[str, PrositIntensityDataset]:
    """Load the Hub splits, encoded once into the ``datasets`` cache."""
    features = datasets.Features(
        {
            "sequence_integer": datasets.Sequence(
                datasets.Value("int8"), length=config.max_sequence_length
            ),
            "precursor_charge": datasets.Value("int8"),
            "collision_energy": datasets.Value("float32"),
            "intensities": datasets.Sequence(
                datasets.Value("float32"), length=config.num_ion_slots
            ),
        }
    )
    columns = [
        "modified_sequence",
        "precursor_charge_onehot",
        "collision_energy_aligned_normed",
        "intensities_raw",
    ]
    hub = datasets.load_dataset(repo, columns=columns).with_format("numpy")
    encoded = hub.map(
        encode_prosit_rows,
        batched=True,
        batch_size=10_000,
        remove_columns=columns,
        features=features,
        fn_kwargs={"max_length": config.max_sequence_length},
        desc="Encoding Prosit peptides",
    )
    return {name: PrositIntensityDataset(split) for name, split in encoded.items()}


class PrositIntensityDataset(Dataset):
    """An encoded Prosit split, optionally restricted to a row subset."""

    def __init__(self, table: datasets.Dataset, indices: np.ndarray | None = None):
        self.table = table.with_format("numpy")
        self.indices = np.arange(len(table)) if indices is None else np.sort(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def rows(self, rows: np.ndarray, columns: list[str]) -> dict[str, np.ndarray]:
        """The given columns of the given table rows, in row order."""
        return self.table.select_columns(columns)[rows]

    def ion_counts(self) -> list[int]:
        """Possible b/y ions per spectrum: the encoder's sequence length."""
        rows = self.rows(self.indices, ["sequence_integer", "precursor_charge"])
        length = (rows["sequence_integer"] > 0).sum(axis=1)
        charge = np.minimum(rows["precursor_charge"], 3)
        return ((length - 1) * 2 * charge).tolist()

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return self.__getitems__([index])[0]

    def __getitems__(self, indices: list[int]) -> list[dict[str, torch.Tensor]]:
        # Read whole batches in row order: one pass over the cache instead of one
        # seek per spectrum.
        rows = self.indices[np.asarray(indices)]
        order = np.argsort(rows)
        table = self.table[rows[order]]
        batch = {
            "sequence_integer": torch.from_numpy(table["sequence_integer"].astype(np.int64)),
            "precursor_charge": torch.from_numpy(table["precursor_charge"].astype(np.int64)),
            "collision_energy": torch.from_numpy(table["collision_energy"]),
            "labels": torch.from_numpy(table["intensities"]),
        }
        restore = np.empty_like(order)
        restore[order] = np.arange(len(order))
        return [{name: values[i] for name, values in batch.items()} for i in restore]

    def subset(self, n_rows: int | None, seed: int) -> PrositIntensityDataset:
        """Return a seeded random subset of at most ``n_rows`` spectra."""
        if n_rows is None or n_rows >= len(self):
            return self
        chosen = np.random.default_rng(seed).choice(self.indices, n_rows, replace=False)
        return PrositIntensityDataset(self.table, chosen)

    def shard(self, index: int, count: int) -> PrositIntensityDataset:
        """Return every ``count``-th spectrum starting at ``index``."""
        if count == 1:
            return self
        return PrositIntensityDataset(self.table, self.indices[index::count])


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
        rows = dataset.rows(
            dataset.indices[start : start + batch_size],
            ["sequence_integer", "precursor_charge", "intensities"],
        )
        intensities = rows["intensities"].astype(np.float64)
        charge = rows["precursor_charge"].astype(np.int64) - 1
        length = (rows["sequence_integer"] > 0).sum(axis=1) - 1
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
