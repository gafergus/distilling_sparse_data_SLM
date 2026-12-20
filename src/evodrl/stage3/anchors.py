"""Unlabeled anchor builders for Stage 3, including two-round blind self-ensemble mixing.

Implements Equation (4):
    q_mix(. | x) = (1 - gamma) * q_base(. | x) + gamma * pi_bar_RL1(. | x)
evaluated strictly on blind unlabeled contexts D_U (never touching evaluation/test data).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from evodrl.core.formatting import AnswerOnlyFormatter
from evodrl.core.schema import DecisionExample, UnlabeledSupervision
from evodrl.core.tasks import TaskAdapter
from evodrl.stage1.annotate import save_unlabeled_supervision
from evodrl.stage2.student import ChoiceStudentModel


def build_self_ensemble_supervision(
    checkpoint_dirs: Sequence[str | Path],
    unlabeled_examples: Sequence[DecisionExample],
    base_supervision: dict[str, UnlabeledSupervision],
    task: TaskAdapter,
    base_anchor: str = "smoothed_votes",
    mix_weight: float = 0.5,
    batch_size: int = 32,
    max_seq_len: int = 2048,
    system_prompt: str | None = None,
    device: str | None = None,
    output_path: str | Path | None = None,
) -> dict[str, UnlabeledSupervision]:
    """Compute blind D_U ensemble predictions from Round-1 RL checkpoints and mix with q_vote.

    Args:
        checkpoint_dirs: Paths to M Round-1 anchored RL checkpoints (e.g., 3 seeds).
        unlabeled_examples: Blind unlabeled pool D_U.
        base_supervision: Stage 1 UnlabeledSupervision map (containing smoothed_votes / calibrated_soft).
        task: TaskAdapter matching Stage 2/3.
        base_anchor: Which Stage 1 distribution to mix with ('smoothed_votes' or 'calibrated_soft').
        mix_weight: Gamma in Eq. (4) (default 0.5 for equal 50/50 blend).
        batch_size: Inference batch size.
        max_seq_len: Max prompt token length.
        system_prompt: Frozen P_0 system prompt.
        device: Torch device string.
        output_path: Optional path to save the updated UnlabeledSupervision JSONL bundle.
    """
    if not checkpoint_dirs:
        raise ValueError("At least one Round-1 RL checkpoint is required for self-ensemble mixing")
    if not (0.0 <= mix_weight <= 1.0):
        raise ValueError(f"mix_weight must be in [0, 1], got {mix_weight}")

    # Accumulate blind probabilities over D_U across all M checkpoints
    accum: list[np.ndarray] = [
        np.zeros(ex.num_candidates, dtype=np.float64) for ex in unlabeled_examples
    ]

    for ckpt in checkpoint_dirs:
        student = ChoiceStudentModel.from_pretrained(ckpt, device=device)
        formatter = AnswerOnlyFormatter(
            task=task,
            tokenizer=student.tokenizer,
            system_prompt=system_prompt,
            max_seq_len=max_seq_len,
        )
        probs = student.predict_probabilities(unlabeled_examples, formatter, batch_size=batch_size)
        for i, p in enumerate(probs):
            accum[i] += np.asarray(p, dtype=np.float64)

    m = float(len(checkpoint_dirs))
    updated: dict[str, UnlabeledSupervision] = {}

    for i, ex in enumerate(unlabeled_examples):
        sup = base_supervision[ex.example_id]
        ens_prob = accum[i] / m
        ens_prob = ens_prob / max(1e-12, float(ens_prob.sum()))

        base_dist = np.asarray(sup.get_target_distribution(base_anchor), dtype=np.float64)
        base_dist = base_dist / max(1e-12, float(base_dist.sum()))

        mixed = (1.0 - mix_weight) * base_dist + mix_weight * ens_prob
        mixed = mixed / max(1e-12, float(mixed.sum()))

        updated[ex.example_id] = sup.model_copy(
            update={
                "self_ensemble_soft": ens_prob.tolist(),
                "mixed_soft": mixed.tolist(),
            }
        )

    if output_path is not None:
        save_unlabeled_supervision(updated, output_path)

    return updated
