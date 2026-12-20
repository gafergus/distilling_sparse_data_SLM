"""Domain-agnostic data schemas for EvoDRL.

Every contextual decision task — recommendation, classification, clinical triage,
financial decision making, routing, or multiple-choice QA — is represented as a
C-way choice problem over a context and a list of candidate options.
"""

from __future__ import annotations

import json
import random
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, model_validator


class DecisionExample(BaseModel):
    """A single contextual decision instance (labeled or unlabeled).

    Attributes:
        example_id: Unique identifier for the instance.
        context: Input context text (e.g., user history, clinical vignette, document, query).
        candidates: Ordered list of C candidate choices (C >= 2).
        label: Optional 0-indexed ground-truth candidate index. None for unlabeled D_U.
        domain: Domain or stratum name for macro metrics and stratified splitting.
        entity_id: Optional entity identifier (e.g., user_id, patient_id, account_id)
            used to enforce entity-disjoint gold isolation and deduplicated evaluation.
        rewards: Optional per-candidate continuous/graded reward vector of length C.
            When omitted, binary exact-match reward I[a == label] is used.
        metadata: Arbitrary task-specific metadata.
    """

    example_id: str
    context: str
    candidates: list[str]
    label: int | None = None
    domain: str = "default"
    entity_id: str | None = None
    rewards: list[float] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_fields(self) -> DecisionExample:
        if len(self.candidates) < 2:
            raise ValueError(f"At least 2 candidates required, got {len(self.candidates)}")
        if self.label is not None and not (0 <= self.label < len(self.candidates)):
            raise ValueError(
                f"label {self.label} out of range for {len(self.candidates)} candidates"
            )
        if self.rewards is not None and len(self.rewards) != len(self.candidates):
            raise ValueError(
                f"rewards length ({len(self.rewards)}) must match candidates ({len(self.candidates)})"
            )
        return self

    @property
    def num_candidates(self) -> int:
        return len(self.candidates)

    def reward_vector(self) -> list[float]:
        """Return the length-C reward vector for this example."""
        if self.rewards is not None:
            return list(self.rewards)
        if self.label is None:
            raise ValueError(f"Cannot compute reward vector for unlabeled example {self.example_id}")
        return [1.0 if i == self.label else 0.0 for i in range(self.num_candidates)]

    def permute_candidates(
        self, permutation: Sequence[int] | None = None, rng: random.Random | None = None
    ) -> tuple[DecisionExample, list[int]]:
        """Return a copy with candidates permuted by `permutation`.

        `permutation[new_idx] = old_idx`.
        Returns `(permuted_example, permutation)`.
        """
        c = self.num_candidates
        if permutation is None:
            perm = list(range(c))
            if rng is not None:
                rng.shuffle(perm)
            else:
                random.shuffle(perm)
        else:
            perm = list(permutation)
            if sorted(perm) != list(range(c)):
                raise ValueError(f"Invalid permutation {perm} for {c} candidates")

        inv_perm = [0] * c
        for new_idx, old_idx in enumerate(perm):
            inv_perm[old_idx] = new_idx

        new_candidates = [self.candidates[old_idx] for old_idx in perm]
        new_label = inv_perm[self.label] if self.label is not None else None
        new_rewards = (
            [self.rewards[old_idx] for old_idx in perm] if self.rewards is not None else None
        )
        permuted = self.model_copy(
            update={
                "candidates": new_candidates,
                "label": new_label,
                "rewards": new_rewards,
            }
        )
        return permuted, perm

    def strip_context(self, placeholder: str = "") -> DecisionExample:
        """Return a context-stripped copy for candidate-only shortcut diagnostics."""
        return self.model_copy(update={"context": placeholder})


def permute_distribution(dist: Sequence[float], permutation: Sequence[int]) -> list[float]:
    """Permute a length-C probability or count vector according to `permutation[new] = old`."""
    return [float(dist[old_idx]) for old_idx in permutation]


def unpermute_distribution(dist: Sequence[float], permutation: Sequence[int]) -> list[float]:
    """Invert `permutation[new] = old` to map a permuted distribution back to original order."""
    c = len(permutation)
    out = [0.0] * c
    for new_idx, old_idx in enumerate(permutation):
        out[old_idx] = float(dist[new_idx])
    return out


class TeacherAnnotation(BaseModel):
    """Single black-box teacher prediction on an example."""

    example_id: str
    teacher_hash: str
    predicted_choice: int | None
    raw_output: str = ""
    retried_extended: bool = False
    truncated: bool = False
    parse_error: bool = False


class HardPseudoLabel(BaseModel):
    """A single row in the flattened per-teacher hard pseudo-label stream D_U^hard."""

    example_id: str
    teacher_hash: str
    pseudo_label: int
    domain: str = "default"


class UnlabeledSupervision(BaseModel):
    """Aggregated multi-teacher supervision for a single unlabeled context x in D_U.

    Stores:
        - vote_counts: Raw integer counts v(x) in Z_{>=0}^C across the K-teacher portfolio.
        - smoothed_votes: Laplace-smoothed vote distribution q_vote(c | x).
        - calibrated_soft: Optional dev-calibrated soft target q_calib(c | x) for ablations.
        - self_ensemble_soft: Optional blind round-1 student ensemble prediction pi_bar_RL1(c | x).
        - mixed_soft: Optional blended anchor q_mix = (1 - gamma) * q_vote + gamma * pi_bar_RL1.
    """

    example_id: str
    num_candidates: int
    vote_counts: list[int]
    smoothed_votes: list[float]
    calibrated_soft: list[float] | None = None
    self_ensemble_soft: list[float] | None = None
    mixed_soft: list[float] | None = None

    def get_target_distribution(self, anchor_type: str = "smoothed_votes") -> list[float]:
        """Return the requested target distribution over C candidates."""
        if anchor_type == "smoothed_votes":
            return self.smoothed_votes
        if anchor_type == "calibrated_soft":
            if self.calibrated_soft is None:
                raise ValueError(f"calibrated_soft not available for {self.example_id}")
            return self.calibrated_soft
        if anchor_type == "self_ensemble_mix":
            if self.mixed_soft is None:
                raise ValueError(f"mixed_soft not available for {self.example_id}")
            return self.mixed_soft
        if anchor_type == "self_ensemble_only":
            if self.self_ensemble_soft is None:
                raise ValueError(f"self_ensemble_soft not available for {self.example_id}")
            return self.self_ensemble_soft
        raise ValueError(f"Unknown anchor_type: {anchor_type}")


def compute_laplace_smoothed_votes(
    vote_counts: Sequence[int], alpha: float = 0.5
) -> list[float]:
    """Compute Equation (3): q_vote(c | x) = (v_c(x) + alpha) / (sum_c' v_c'(x) + C * alpha)."""
    c = len(vote_counts)
    total = float(sum(vote_counts)) + c * alpha
    if total <= 0.0:
        return [1.0 / c] * c
    return [(float(v) + alpha) / total for v in vote_counts]


def save_examples_jsonl(examples: Iterable[DecisionExample], path: str | Path) -> None:
    """Serialize DecisionExample objects to a JSONL file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(ex.model_dump_json() + "\n")


def load_examples_jsonl(path: str | Path) -> list[DecisionExample]:
    """Load DecisionExample objects from a JSONL file."""
    path = Path(path)
    examples: list[DecisionExample] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            examples.append(DecisionExample.model_validate_json(line))
    return examples


def save_jsonl(records: Iterable[BaseModel | dict[str, Any]], path: str | Path) -> None:
    """Serialize Pydantic models or dicts to JSONL."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            if isinstance(rec, BaseModel):
                f.write(rec.model_dump_json() + "\n")
            else:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load arbitrary JSON objects from a JSONL file."""
    path = Path(path)
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows
