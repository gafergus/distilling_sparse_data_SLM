"""RQ3 Diagnostics: Candidate-Only Shortcut Check & Gold-Memorization Pre-Flight Check."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel

from evodrl.core.schema import DecisionExample
from evodrl.core.tasks import TaskAdapter
from evodrl.eval.metrics import evaluate_student
from evodrl.stage2.student import ChoiceStudentModel


class CandidateShortcutReport(BaseModel):
    """Detects whether a student exploits candidate-structure shortcuts on dev vs eval (Sec 6.4)."""

    dev_candidate_only_macro: float
    eval_candidate_only_macro: float
    random_baseline: float
    dev_shortcut_gap: float
    shortcut_warning: bool


class GoldMemorizationReport(BaseModel):
    """Pre-flight check before Stage 3 RL to verify D_L^rl was not memorized in Stage 2."""

    rl_gold_macro_hit1: float
    rl_gold_micro_hit1: float
    threshold: float
    memorization_detected: bool


def candidate_only_shortcut_check(
    student: ChoiceStudentModel,
    dev_examples: Sequence[DecisionExample],
    eval_examples: Sequence[DecisionExample],
    task: TaskAdapter,
    system_prompt: str | None = None,
    batch_size: int = 32,
    max_seq_len: int = 2048,
    gap_warning_threshold: float = 0.10,
) -> CandidateShortcutReport:
    """Strip all context and compare candidate-only accuracy on dev vs eval."""
    dev_stripped = [ex.strip_context() for ex in dev_examples if ex.label is not None]
    eval_stripped = [ex.strip_context() for ex in eval_examples if ex.label is not None]

    dev_res = evaluate_student(
        student, dev_stripped, task, system_prompt=system_prompt, batch_size=batch_size, max_seq_len=max_seq_len
    )
    eval_res = evaluate_student(
        student, eval_stripped, task, system_prompt=system_prompt, batch_size=batch_size, max_seq_len=max_seq_len
    )
    avg_c = (
        sum(ex.num_candidates for ex in dev_stripped) / len(dev_stripped)
        if dev_stripped
        else 2.0
    )
    rand_base = 1.0 / avg_c
    gap = dev_res.macro_hit1 - eval_res.macro_hit1
    return CandidateShortcutReport(
        dev_candidate_only_macro=dev_res.macro_hit1,
        eval_candidate_only_macro=eval_res.macro_hit1,
        random_baseline=rand_base,
        dev_shortcut_gap=gap,
        shortcut_warning=(gap >= gap_warning_threshold),
    )


def gold_memorization_check(
    student: ChoiceStudentModel,
    rl_gold: Sequence[DecisionExample],
    task: TaskAdapter,
    system_prompt: str | None = None,
    batch_size: int = 32,
    max_seq_len: int = 2048,
    threshold: float = 0.80,
) -> GoldMemorizationReport:
    """Measure Stage 2 student accuracy on D_L^rl before launching Stage 3 RL."""
    res = evaluate_student(
        student, rl_gold, task, system_prompt=system_prompt, batch_size=batch_size, max_seq_len=max_seq_len
    )
    return GoldMemorizationReport(
        rl_gold_macro_hit1=res.macro_hit1,
        rl_gold_micro_hit1=res.micro_hit1,
        threshold=threshold,
        memorization_detected=(res.micro_hit1 >= threshold),
    )
