"""Evaluation metrics, paired within-domain cluster bootstrap, and RQ3 diagnostics."""

from evodrl.eval.diagnostics import (
    CandidateShortcutReport,
    GoldMemorizationReport,
    candidate_only_shortcut_check,
    gold_memorization_check,
)
from evodrl.eval.metrics import (
    BootstrapComparison,
    EvaluationResult,
    evaluate_student,
    paired_cluster_bootstrap,
)

__all__ = [
    "BootstrapComparison",
    "CandidateShortcutReport",
    "EvaluationResult",
    "GoldMemorizationReport",
    "candidate_only_shortcut_check",
    "evaluate_student",
    "gold_memorization_check",
    "paired_cluster_bootstrap",
]
