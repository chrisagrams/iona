"""De novo peptide sequencing on a pretrained Iona encoder.

- ``train``: fine-tuning entry point, ``python -m iona.finetune.denovo``.
- ``metrics``: Casanovo-style residue and peptide matching, and precision-coverage area.
- ``trainer``: Trainer that scores decoded peptides on evaluation.
- ``predict``: the ``iona-denovo`` CLI for MGF files.

The model and its configuration are ``IonaForDenovo`` and ``IonaDenovoConfig``,
with the other Iona heads.
"""
