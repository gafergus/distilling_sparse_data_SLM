"""Core data structures, task abstractions, formatting, splitting, and LLM backends."""

from evodrl.core.config import (
    EvalConfig,
    EvoDRLConfig,
    Stage1Config,
    Stage2Config,
    Stage3Config,
)
from evodrl.core.presets import FREE_MODEL_PRESETS, ModelPreset, format_presets_table, get_preset
from evodrl.core.schema import (
    DecisionExample,
    HardPseudoLabel,
    TeacherAnnotation,
    UnlabeledSupervision,
    load_examples_jsonl,
    save_examples_jsonl,
)

__all__ = [
    "FREE_MODEL_PRESETS",
    "DecisionExample",
    "EvalConfig",
    "EvoDRLConfig",
    "HardPseudoLabel",
    "ModelPreset",
    "Stage1Config",
    "Stage2Config",
    "Stage3Config",
    "TeacherAnnotation",
    "UnlabeledSupervision",
    "format_presets_table",
    "get_preset",
    "load_examples_jsonl",
    "save_examples_jsonl",
]
