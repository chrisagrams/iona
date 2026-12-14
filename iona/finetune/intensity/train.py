"""Train a Prosit-style fragment-intensity head on a pretrained Iona encoder."""

from __future__ import annotations

import logging
import os
from dataclasses import asdict, dataclass
from pathlib import Path

from transformers import HfArgumentParser, TrainingArguments, set_seed

from iona.callbacks import WalltimeCheckpointCallback
from iona.configuration_iona import IonaConfig, IonaIntensityPredictionConfig
from iona.finetune.intensity.data import (
    IonaIntensityProcessor,
    fit_intensity_prior,
    load_prosit_splits,
    sample_rows,
)
from iona.finetune.intensity.trainer import (
    IntensityTrainer,
    SpectralAngleMetric,
)
from iona.modeling_iona import IonaForIntensityPrediction
from iona.wandb_distributed import finetune_wandb_run

logger = logging.getLogger(__name__)


@dataclass
class IntensityModelArguments:
    pretrained_path: str
    random_init: bool = False
    freeze_encoder: bool = True
    # False is the encoder-free control: the head sees only Prosit's metadata.
    use_encoder_states: bool = True
    head_hidden_size: int = 256
    head_dropout: float = 0.1


@dataclass
class IntensityDataArguments:
    dataset_repo: str = "Wilhelmlab/Prosit-2020-HCD"
    max_train_samples: int | None = None
    prior_samples: int = 2_000_000
    eval_samples: int = 50_000
    max_test_samples: int | None = None
    # Max padded ions^2 summed over a training batch; bounds the attention-bias memory.
    ion_pair_budget: int = 2**21
    # Also cap padded ions (spectra x longest) per batch; needed when fine-tuning the encoder.
    ion_budget: int | None = None


@dataclass
class IntensityTrainingArguments(TrainingArguments):
    wandb_project: str | None = None
    wandb_entity: str | None = None
    # A fresh head wants ~1e-3 (--learning_rate); pretrained encoder weights far less.
    encoder_learning_rate: float = 1e-5


def build_model(model_args: IntensityModelArguments) -> IonaForIntensityPrediction:
    """Load the encoder of a pretraining checkpoint under a fresh head, or a same-shaped random model."""
    config = IonaIntensityPredictionConfig(
        encoder=IonaConfig.from_pretrained(model_args.pretrained_path),
        head_hidden_size=model_args.head_hidden_size,
        head_dropout=model_args.head_dropout,
        use_encoder_states=model_args.use_encoder_states,
    )
    if model_args.random_init:
        model = IonaForIntensityPrediction(config)
    else:
        model = IonaForIntensityPrediction.from_pretrained(
            model_args.pretrained_path, config=config
        )
    if model_args.freeze_encoder:
        model.freeze_encoder()
    return model


def main(argv: list[str] | None = None) -> int:
    parser = HfArgumentParser(
        (IntensityModelArguments, IntensityDataArguments, IntensityTrainingArguments)  # pyright: ignore[reportArgumentType]
    )
    model_args, data_args, training_args = parser.parse_args_into_dataclasses(
        args=argv, args_file_flag="--args_file"
    )
    if not model_args.freeze_encoder and not model_args.use_encoder_states:
        parser.error("--freeze_encoder false needs an encoder; drop --use_encoder_states false")
    logging.basicConfig(format="%(asctime)s %(name)s: %(message)s")
    logger.setLevel(logging.INFO)
    out_dir = Path(training_args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # The processor builds the model inputs from columns forward() does not take.
    training_args.remove_unused_columns = False
    # Score each batch as it comes instead of holding every prediction of the test split.
    training_args.batch_eval_metrics = True
    # Checkpointing recomputes encoder activations, which only a trained encoder has.
    training_args.gradient_checkpointing = (
        training_args.gradient_checkpointing and not model_args.freeze_encoder
    )
    set_seed(training_args.seed)

    with finetune_wandb_run(
        project=training_args.wandb_project,
        entity=training_args.wandb_entity,
        run_name=training_args.run_name or out_dir.name,
        output_dir=out_dir,
        config={"model_args": asdict(model_args), "data": asdict(data_args)},
    ):
        return train_and_evaluate(model_args, data_args, training_args)


def train_and_evaluate(
    model_args: IntensityModelArguments,
    data_args: IntensityDataArguments,
    training_args: IntensityTrainingArguments,
) -> int:
    seed = training_args.seed
    model = build_model(model_args)
    config = model.config
    # Rank 0 downloads and encodes the splits; the other ranks then read its cache.
    with training_args.main_process_first(local=False, desc="Prosit data"):
        data = load_prosit_splits(data_args.dataset_repo, config)
    train = sample_rows(data["train"], data_args.max_train_samples, seed)
    validation = sample_rows(data["val"], data_args.eval_samples, seed)
    test = sample_rows(data["test"], data_args.max_test_samples, seed)
    processor = IonaIntensityProcessor(
        fit_intensity_prior(sample_rows(train, data_args.prior_samples, seed + 1), config),
        max_fragment_charge=config.max_fragment_charge,
    )
    if training_args.process_index == 0:
        origin = "RANDOM INIT (control)" if model_args.random_init else model_args.pretrained_path
        logger.info(
            "%s trainable parameters; train spectra: %s; encoder from %s; "
            "freeze_encoder=%s; use_encoder_states=%s",
            f"{model.num_parameters(only_trainable=True):,}",
            f"{len(train):,}",
            origin,
            model_args.freeze_encoder,
            model_args.use_encoder_states,
        )

    trainer = IntensityTrainer(
        model=model,
        args=training_args,
        train_dataset=train,
        eval_dataset=validation,
        data_collator=processor,
        processing_class=processor,
        compute_metrics=SpectralAngleMetric(),
        ion_pair_budget=data_args.ion_pair_budget,
        ion_budget=data_args.ion_budget,
        encoder_learning_rate=training_args.encoder_learning_rate,
    )
    if deadline := os.environ.get("IONA_JOB_DEADLINE_EPOCH"):
        margin = float(os.environ.get("IONA_CHECKPOINT_MARGIN_SECONDS", "900"))
        trainer.add_callback(WalltimeCheckpointCallback(float(deadline), margin))
    # Trainer.train() does not read args.resume_from_checkpoint on its own.
    trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
    if trainer.state.global_step < trainer.state.max_steps:
        # Stopped at the walltime margin after saving a checkpoint; the test
        # pass would not fit, so resume and evaluate in the next job.
        logger.warning("stopped early at step %d; resume to finish", trainer.state.global_step)
        return 0
    trainer.save_model()

    metrics = trainer.evaluate(eval_dataset=test, metric_key_prefix="test")
    trainer.log_metrics("test", metrics)
    trainer.save_metrics("test", metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
