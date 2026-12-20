"""Stage 3 (Reinforce): Teacher-anchored few-shot RL (Exact-PG, GRPO, Self-Ensemble)."""

from evodrl.stage3.anchors import build_self_ensemble_supervision
from evodrl.stage3.reinforce import Stage3Reinforcer, Stage3Result

__all__ = [
    "Stage3Reinforcer",
    "Stage3Result",
    "build_self_ensemble_supervision",
]
