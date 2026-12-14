"""Ion-budget Trainer and spectral-angle metric for intensity fine-tuning."""

from __future__ import annotations

import os
from typing import cast

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import EvalPrediction, Trainer

from iona.denoising import PeakBudgetBatchSampler
from iona.finetune.intensity.data import PrositIntensityDataset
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


class SpectralAngleMetric:
    """Mean and median spectral angle, accumulated batch by batch (``batch_eval_metrics``)."""

    def __init__(self):
        self.angles: list[torch.Tensor] = []

    def __call__(self, prediction: EvalPrediction, compute_result: bool) -> dict[str, float]:
        predicted = torch.as_tensor(prediction.predictions).float()
        labels = torch.as_tensor(prediction.label_ids).float()
        scored = labels >= 0
        has_signal = (labels.clamp_min(0.0) * scored).sum(dim=-1) > 0
        angles = masked_spectral_angle(predicted.clamp_min(0.0), labels, scored & (predicted >= 0))
        self.angles.append(angles[has_signal].cpu())
        if not compute_result:
            return {}
        angles = torch.cat(self.angles).numpy()
        self.angles = []
        return {
            "spectral_angle_mean": float(angles.mean()),
            "spectral_angle_median": float(np.median(angles)),
        }
