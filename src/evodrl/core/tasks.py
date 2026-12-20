"""Task adapters that map any application domain onto EvoDRL's C-way decision interface."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence

from evodrl.core.config import TaskConfig
from evodrl.core.schema import DecisionExample

RewardFn = Callable[[DecisionExample, int], float]


def default_binary_reward(example: DecisionExample, action: int) -> float:
    """Exact binary match reward r(x, a) = I[a == y], or custom per-candidate reward."""
    if example.rewards is not None:
        return float(example.rewards[action])
    if example.label is None:
        raise ValueError(f"Unlabeled example {example.example_id} has no reward")
    return 1.0 if action == example.label else 0.0


class TaskAdapter(ABC):
    """Base interface for rendering contexts/candidates and parsing discrete choices."""

    def __init__(self, config: TaskConfig) -> None:
        self.config = config

    def choice_label(self, index: int) -> str:
        """Map 0-indexed choice index to its string label ('1'..'C' or 'A'..'Z')."""
        if self.config.choice_style == "alpha":
            return chr(ord("A") + index)
        return str(index + 1)

    def choice_labels(self, num_candidates: int) -> list[str]:
        return [self.choice_label(i) for i in range(num_candidates)]

    @abstractmethod
    def format_user_prompt(
        self,
        example: DecisionExample,
        context_template: str | None = None,
        pre_answer_guidance: str | None = None,
    ) -> str:
        """Render the user turn prompt for a given DecisionExample."""

    def default_system_prompt(self) -> str:
        return self.config.system_prompt

    def parse_choice(self, text: str, num_candidates: int) -> int | None:
        """Parse a black-box LLM's text response into a 0-indexed choice in [0, C-1].

        Handles both bare answers ('3', 'B') and verbose CoT responses ending with
        an explicit choice marker ('Answer: 3', 'Choice: B', '\\boxed{3}', etc.).
        """
        if not text:
            return None
        cleaned = text.strip()
        labels = self.choice_labels(num_candidates)
        label_to_idx = {lbl.upper(): i for i, lbl in enumerate(labels)}

        # 1. Exact single-token match
        if cleaned.upper() in label_to_idx:
            return label_to_idx[cleaned.upper()]

        # 2. Explicit answer patterns (search from the end of the response)
        label_pattern = "|".join(re.escape(lbl) for lbl in labels)
        explicit_patterns = [
            rf"(?:final\s+answer|answer|choice|option|selection|prediction)\s*[:=\-\s]*\*?\*?\s*\(?({label_pattern})\)?\b",
            rf"\\boxed\{{\s*({label_pattern})\s*\}}",
            rf"^\s*\(?({label_pattern})\)?[\.\):]?\s*$",
        ]
        for pat in explicit_patterns:
            matches = list(re.finditer(pat, cleaned, flags=re.IGNORECASE | re.MULTILINE))
            if matches:
                tok = matches[-1].group(1).upper()
                if tok in label_to_idx:
                    return label_to_idx[tok]

        # 3. Last line fallback
        last_line = cleaned.splitlines()[-1].strip()
        if self.config.choice_style == "numeric":
            nums = re.findall(r"\b(\d+)\b", last_line)
            if nums:
                cand = nums[-1]
                if cand in label_to_idx:
                    return label_to_idx[cand]
        else:
            letters = re.findall(r"\b([A-Za-z])\b", last_line)
            if letters:
                cand = letters[-1].upper()
                if cand in label_to_idx:
                    return label_to_idx[cand]

        # 4. Last standalone valid choice anywhere in output
        tokens = re.findall(rf"\b({label_pattern})\b", cleaned, flags=re.IGNORECASE)
        if tokens:
            return label_to_idx[tokens[-1].upper()]

        return None


class GenericChoiceTask(TaskAdapter):
    """Domain-agnostic C-way contextual decision task adapter."""

    def format_user_prompt(
        self,
        example: DecisionExample,
        context_template: str | None = None,
        pre_answer_guidance: str | None = None,
    ) -> str:
        if context_template:
            context_block = context_template.format(
                context=example.context,
                domain=example.domain,
                entity_id=example.entity_id or "",
            )
        else:
            domain_prefix = f"[Domain: {example.domain}]\n" if example.domain != "default" else ""
            context_block = f"{domain_prefix}{self.config.context_label}:\n{example.context}"

        cand_lines = [
            f"{self.choice_label(i)}. {cand}" for i, cand in enumerate(example.candidates)
        ]
        cand_block = f"{self.config.candidates_label}:\n" + "\n".join(cand_lines)

        guidance = (
            pre_answer_guidance
            if pre_answer_guidance
            else f"Respond with ONLY the option label ({self.choice_label(0)}-{self.choice_label(example.num_candidates - 1)})."
        )
        return f"{context_block}\n\n{cand_block}\n\n{guidance}"


class RecommendationTask(GenericChoiceTask):
    """Recommendation adapter matching the paper's 5-way next-behavior choice framing."""

    def __init__(self, config: TaskConfig) -> None:
        if config.context_label == "Context":
            config = config.model_copy(
                update={
                    "context_label": "User History",
                    "candidates_label": "Candidate Items",
                }
            )
        super().__init__(config)


class ClassificationTask(GenericChoiceTask):
    """Classification adapter where all examples share a fixed label set (e.g., triage, finance)."""

    def __init__(self, config: TaskConfig) -> None:
        if config.context_label == "Context":
            config = config.model_copy(
                update={
                    "context_label": "Input",
                    "candidates_label": "Classes",
                }
            )
        super().__init__(config)

    def build_example(
        self,
        example_id: str,
        context: str,
        label: int | str | None = None,
        domain: str = "default",
        entity_id: str | None = None,
        candidates: Sequence[str] | None = None,
    ) -> DecisionExample:
        cands = list(candidates or self.config.fixed_candidates or [])
        if len(cands) < 2:
            raise ValueError("ClassificationTask requires fixed_candidates or explicit candidates")
        int_label: int | None
        if isinstance(label, str):
            int_label = cands.index(label)
        else:
            int_label = label
        return DecisionExample(
            example_id=example_id,
            context=context,
            candidates=cands,
            label=int_label,
            domain=domain,
            entity_id=entity_id,
        )


class MultipleChoiceQATask(GenericChoiceTask):
    """Multiple-choice QA / reasoning adapter with per-question candidate options."""

    def __init__(self, config: TaskConfig) -> None:
        if config.context_label == "Context":
            config = config.model_copy(
                update={
                    "context_label": "Question & Context",
                    "candidates_label": "Options",
                }
            )
        super().__init__(config)


def build_task_adapter(config: TaskConfig) -> TaskAdapter:
    """Factory returning the configured TaskAdapter."""
    mapping: dict[str, type[TaskAdapter]] = {
        "generic": GenericChoiceTask,
        "recommendation": RecommendationTask,
        "classification": ClassificationTask,
        "multiple_choice_qa": MultipleChoiceQATask,
    }
    cls = mapping.get(config.task_type)
    if cls is None:
        raise ValueError(f"Unknown task_type: {config.task_type}")
    return cls(config)
