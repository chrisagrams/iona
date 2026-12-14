"""Ion-budget Trainer, validation metrics and test-split evaluation for intensity fine-tuning."""

from __future__ import annotations

import os
from typing import cast

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import EvalPrediction, Trainer

from iona.denoising import PeakBudgetBatchSampler
from iona.finetune.intensity.data import IonaIntensityProcessor, PrositIntensityDataset
from iona.modeling_iona import IonaForIntensityPrediction, masked_spectral_angle


class IntensityTrainer(Trainer):
    """Batch spectra by padded ion-pair count; attention bias memory is O(N^2)."""

    def __init__(
        self,
        *args,
        ion_pair_budget: int,
        ion_budget: int | None = None,
        encoder_learning_rate: float | None = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.ion_pair_budget = ion_pair_budget
        self.ion_budget = ion_budget
        self.encoder_learning_rate = encoder_learning_rate

    def _save_rng_state(self, output_dir: str) -> None:
        # As in IonaTrainer: many ranks racing os.makedirs on a distributed
        # filesystem can raise a spurious FileExistsError, so rank 0 creates it.
        if self.args.world_size > 1:
            if self.args.process_index == 0:
                os.makedirs(output_dir, exist_ok=True)
            self.accelerator.wait_for_everyone()
        super()._save_rng_state(output_dir)

    def create_optimizer(self, model=None):
        # Build the stock optimizer, then give encoder parameters their own
        # learning rate: a fresh head wants ~1e-3, pretrained weights far less.
        optimizer = super().create_optimizer(model)
        if self.encoder_learning_rate is None:
            return optimizer
        opt_model = cast(IonaForIntensityPrediction, self.model if model is None else model)
        encoder_ids = {id(p) for p in opt_model.iona.parameters()}
        groups = []
        for group in optimizer.param_groups:
            settings = {k: v for k, v in group.items() if k != "params"}
            head = [p for p in group["params"] if id(p) not in encoder_ids]
            encoder = [p for p in group["params"] if id(p) in encoder_ids]
            if head:
                groups.append({**settings, "params": head})
            if encoder:
                groups.append({**settings, "params": encoder, "lr": self.encoder_learning_rate})
        optimizer.param_groups.clear()
        for group in groups:
            optimizer.add_param_group(group)
        return optimizer

    def _budget_loader(self, dataset: PrositIntensityDataset, num_processes: int) -> DataLoader:
        return DataLoader(
            dataset,
            batch_sampler=PeakBudgetBatchSampler(
                lengths=dataset.ion_counts(),
                peak_pair_budget=self.ion_pair_budget,
                seed=self.args.data_seed or self.args.seed,
                num_processes=num_processes,
                peak_budget=self.ion_budget,
            ),
            collate_fn=self.data_collator,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
        )

    def get_train_dataloader(self) -> DataLoader:
        dataset = cast(PrositIntensityDataset, self.train_dataset)
        dataloader = self._budget_loader(dataset, self.accelerator.num_processes)
        self.accelerator.even_batches = False
        return self.accelerator.prepare(dataloader)

    def get_eval_dataloader(self, eval_dataset=None) -> DataLoader:
        # Gathering eval predictions needs equal batches on every rank; the
        # variable-size training loader turns that off.
        self.accelerator.even_batches = True
        return super().get_eval_dataloader(eval_dataset)


def summarize_spectral_angles(angles: np.ndarray, charges: np.ndarray, prefix: str) -> dict:
    """Mean/median angle overall and median per precursor charge."""
    metrics = {
        f"{prefix}spectral_angle_mean": float(angles.mean()),
        f"{prefix}spectral_angle_median": float(np.median(angles)),
        f"{prefix}n": int(len(angles)),
    }
    for charge in np.unique(charges):
        selected = angles[charges == charge]
        metrics[f"{prefix}spectral_angle_median_charge_{int(charge)}"] = float(np.median(selected))
        metrics[f"{prefix}n_charge_{int(charge)}"] = int(len(selected))
    return metrics


def _scored(labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scored = labels >= 0
    return scored, (labels.clamp_min(0.0) * scored).sum(dim=-1) > 0


def intensity_metrics(prediction: EvalPrediction) -> dict[str, float]:
    """Trainer metrics on an in-memory validation subset."""
    predicted = torch.as_tensor(np.asarray(prediction.predictions))
    labels = torch.as_tensor(np.asarray(prediction.label_ids))
    scored, has_signal = _scored(labels)
    angles = masked_spectral_angle(predicted.clamp_min(0.0), labels, scored & (predicted >= 0))
    angles = angles[has_signal].numpy()
    return {
        "spectral_angle_mean": float(angles.mean()),
        "spectral_angle_median": float(np.median(angles)),
    }


@torch.no_grad()
def evaluate_split(
    model: IonaForIntensityPrediction,
    dataset: PrositIntensityDataset,
    processor: IonaIntensityProcessor,
    *,
    ion_pair_budget: int,
    num_workers: int,
    autocast_dtype: torch.dtype | None,
) -> dict[str, np.ndarray]:
    """Stream a split through the model and the input prior, keeping only angles."""
    model.eval()
    device = next(model.parameters()).device
    loader = DataLoader(
        dataset,
        batch_sampler=PeakBudgetBatchSampler(dataset.ion_counts(), ion_pair_budget, seed=0),
        num_workers=num_workers,
        collate_fn=processor,
    )
    intensity_prior = torch.from_numpy(processor.intensity_prior).float().to(device)
    model_angles, prior_angles, charges = [], [], []
    for batch in loader:
        batch = {name: values.to(device, non_blocking=True) for name, values in batch.items()}
        labels = batch.pop("labels")
        with torch.autocast(device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
            predicted = model(**batch).intensities
        scored, has_signal = _scored(labels)
        valid = predicted >= 0
        charge = batch["precursor_charge"]
        prior = intensity_prior[charge - 1, batch["peptide_length"] - 1]
        model_angles.append(masked_spectral_angle(predicted, labels, scored & valid)[has_signal])
        prior_angles.append(masked_spectral_angle(prior, labels, scored & valid)[has_signal])
        charges.append(charge[has_signal])
    return {
        "model": torch.cat(model_angles).cpu().numpy(),
        "prior": torch.cat(prior_angles).cpu().numpy(),
        "charge": torch.cat(charges).cpu().numpy(),
    }


def gather_arrays(parts: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Concatenate each process's evaluation arrays (identity when not distributed)."""
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return parts
    gathered: list[dict[str, np.ndarray] | None] = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(gathered, parts)
    return {name: np.concatenate([cast(dict, part)[name] for part in gathered]) for name in parts}
