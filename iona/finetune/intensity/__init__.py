"""Prosit-style fragment-intensity prediction on a pretrained Iona encoder.

- ``train``: fine-tuning entry point, ``python -m iona.finetune.intensity``.
- ``data``: theoretical ion ladder, input processor, Prosit dataset and intensity prior.
- ``trainer``: ion-budget Trainer, validation metrics and holdout evaluation.
- ``predict``: the ``iona-intensity`` spectral-library CLI.

The model and its configuration are ``IonaForIntensityPrediction`` and
``IonaIntensityPredictionConfig``, with the other Iona heads.
"""
