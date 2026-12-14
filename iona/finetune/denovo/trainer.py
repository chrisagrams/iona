"""Train the peptide decoder with the Hugging Face Trainer, scoring decoded peptides on evaluation."""

from __future__ import annotations

import torch

from iona.finetune.denovo.metrics import DenovoMetrics, residue_masses
from iona.train import IonaTrainer


class DenovoTrainer(IonaTrainer):
    """Score decoded peptides on evaluation."""

    def __init__(
        self,
        *args,
        decode_rows: int = 2000,
        precursor_tolerance_ppm: float = 50.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.decode_rows = decode_rows
        self.precursor_tolerance_ppm = precursor_tolerance_ppm

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix: str = "eval"):
        """Teacher-forced loss from Trainer, plus metrics on decoded peptides."""
        metrics = super().evaluate(eval_dataset, ignore_keys, metric_key_prefix)
        dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
        if self.decode_rows > 0 and dataset is not None:
            decoded = {
                f"{metric_key_prefix}_{name}": value
                for name, value in self.decoding_metrics(dataset).items()
            }
            self.log(decoded)
            metrics.update(decoded)
        return metrics

    @torch.no_grad()
    def decoding_metrics(self, dataset) -> dict[str, float]:
        """Decode the first decode_rows spectra, split across processes, and score them."""
        model = self.accelerator.unwrap_model(self.model)
        tokenizer = self.processing_class
        token_masses = tokenizer.token_masses
        rows = range(min(len(dataset), self.decode_rows))
        shard = rows[self.args.process_index :: self.args.world_size]
        metrics = DenovoMetrics()
        step = self.args.per_device_eval_batch_size
        for start in range(0, len(shard), step):
            batch = self.data_collator([dataset[index] for index in shard[start : start + step]])
            labels = batch.pop("labels")
            batch = {key: value.to(self.args.device) for key, value in batch.items()}
            with self.autocast_smart_context_manager():
                output = model.generate(
                    **batch,
                    tokenizer=tokenizer,
                    precursor_tolerance_ppm=self.precursor_tolerance_ppm,
                )
            for sequence, label, fits in zip(
                output.sequences.tolist(), labels.tolist(), output.precursor_match.tolist()
            ):
                metrics.update(
                    residue_masses(sequence, token_masses, tokenizer.eos_token_id),
                    residue_masses(label, token_masses, tokenizer.eos_token_id),
                    fits,
                )
        counts = torch.tensor(metrics.counts, dtype=torch.long, device=self.args.device)
        return DenovoMetrics.compute_from(self.accelerator.reduce(counts, reduction="sum").tolist())
