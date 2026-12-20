"""EvoDRL: Evolve, Distill, and Reinforce for general-purpose compact SLM training under sparse feedback."""

from evodrl.core.config import EvoDRLConfig
from evodrl.core.schema import (
    DecisionExample,
    HardPseudoLabel,
    TeacherAnnotation,
    UnlabeledSupervision,
)

__version__ = "0.1.0"

__all__ = [
    "DecisionExample",
    "EvoDRLConfig",
    "HardPseudoLabel",
    "TeacherAnnotation",
    "UnlabeledSupervision",
    "__version__",
]
