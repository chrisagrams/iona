"""Ion-budget Trainer and spectral-angle metric for intensity fine-tuning."""

from __future__ import annotations

from typing import cast

import datasets
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import EvalPrediction

from iona.denoising import PeakBudgetBatchSampler
from iona.modeling_iona import IonaForIntensityPrediction, scored_spectral_angles
from iona.train import IonaTrainer


class IntensityTrainer(IonaTrainer):
    """Batch spectra by padded ion-pair count; attention bias memory is O(N^2)."""

    def __init__(
        self,
        *args,
        ion_pair_budget: int,
        ion_budget: int | None = None,
        encoder_learning_rate: float,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.ion_pair_budget = ion_pair_budget
        self.ion_budget = ion_budget
        self.encoder_learning_rate = encoder_learning_rate

    def create_optimizer(self, model=None):
        # Build the stock optimizer, then give encoder parameters their own
        # learning rate: a fresh head wants ~1e-3, pretrained weights far less.
        # A frozen encoder has no trainable parameters, so its group stays empty.
        optimizer = super().create_optimizer(model)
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

    def get_train_dataloader(self) -> DataLoader:
        dataset = cast(datasets.Dataset, self.train_dataset)
        # One numpy read of the whole column; a lazy Column would be read row by row.
        num_ions = dataset.select_columns(["num_ions"]).with_format("numpy")[:]["num_ions"]
        seed = self.args.data_seed if self.args.data_seed is not None else self.args.seed
        dataloader = DataLoader(
            dataset,
            batch_sampler=PeakBudgetBatchSampler(
                # Python ints: squaring numpy int32 ion counts in the budget could overflow.
                lengths=num_ions.tolist(),
                peak_pair_budget=self.ion_pair_budget,
                seed=seed,
                num_processes=self.accelerator.num_processes,
                peak_budget=self.ion_budget,
            ),
            collate_fn=self.data_collator,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
        )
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
        # The model marks impossible ions with -1.
        self.angles.append(scored_spectral_angles(predicted, labels, predicted >= 0).cpu())
        if not compute_result:
            return {}
        angles = torch.cat(self.angles).numpy()
        self.angles = []
        return {
            "spectral_angle_mean": float(angles.mean()),
            "spectral_angle_median": float(np.median(angles)),
        }
