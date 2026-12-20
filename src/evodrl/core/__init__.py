"""Core data structures, task abstractions, formatting, splitting, and LLM backends."""

from evodrl.core.config import (
    EvalConfig,
    EvoDRLConfig,
    Stage1Config,
    Stage2Config,
    Stage3Config,
)
from evodrl.core.schema import (
    DecisionExample,
    HardPseudoLabel,
    TeacherAnnotation,
    UnlabeledSupervision,
    load_examples_jsonl,
    save_examples_jsonl,
)

__all__ = [
    "DecisionExample",
    "EvalConfig",
    "EvoDRLConfig",
    "HardPseudoLabel",
    "Stage1Config",
    "Stage2Config",
    "Stage3Config",
    "TeacherAnnotation",
    "UnlabeledSupervision",
    "load_examples_jsonl",
    "save_examples_jsonl",
]
