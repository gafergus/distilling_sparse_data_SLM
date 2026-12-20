"""Evolved black-box DecisionProgram representation and strict hash deduplication."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import Counter
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field

from evodrl.core.schema import DecisionExample
from evodrl.core.tasks import TaskAdapter

ExampleSelectionRule = Literal["none", "random", "domain_matched", "tfidf_similar", "recent"]


def _normalize_text(text: str) -> str:
    """Canonicalize whitespace so functionally identical program aliases share a hash."""
    return re.sub(r"\s+", " ", text.strip())


def _tokenize_simple(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9_]+", text.lower())


def select_few_shot_examples(
    query: DecisionExample,
    pool: Sequence[DecisionExample],
    rule: ExampleSelectionRule,
    k: int = 3,
    seed: int = 0,
) -> list[DecisionExample]:
    """Select up to k few-shot demonstrations from D_L^fit according to `rule`."""
    if rule == "none" or k <= 0 or not pool:
        return []

    labeled_pool = [ex for ex in pool if ex.label is not None and ex.example_id != query.example_id]
    if not labeled_pool:
        return []

    if rule == "recent":
        return labeled_pool[-k:]

    if rule == "random":
        rng = random.Random(f"{seed}:{query.example_id}")
        if len(labeled_pool) <= k:
            return list(labeled_pool)
        return rng.sample(labeled_pool, k)

    if rule == "domain_matched":
        same_dom = [ex for ex in labeled_pool if ex.domain == query.domain]
        candidates = same_dom if len(same_dom) >= k else labeled_pool
        rng = random.Random(f"{seed}:{query.example_id}")
        if len(candidates) <= k:
            return list(candidates)
        return rng.sample(candidates, k)

    if rule == "tfidf_similar":
        q_tokens = Counter(_tokenize_simple(query.context))
        if not q_tokens:
            return labeled_pool[:k]
        # Lightweight IDF over pool
        df: Counter[str] = Counter()
        doc_tfs: list[Counter[str]] = []
        for ex in labeled_pool:
            tf = Counter(_tokenize_simple(ex.context))
            doc_tfs.append(tf)
            for tok in tf:
                df[tok] += 1
        n_docs = len(labeled_pool)

        def _cosine(tf_a: Counter[str], tf_b: Counter[str]) -> float:
            common = set(tf_a) & set(tf_b)
            if not common:
                return 0.0
            dot = 0.0
            for t in common:
                idf = math.log((n_docs + 1.0) / (df[t] + 1.0)) + 1.0
                dot += (tf_a[t] * idf) * (tf_b[t] * idf)
            norm_a = math.sqrt(
                sum((v * (math.log((n_docs + 1.0) / (df[t] + 1.0)) + 1.0)) ** 2 for t, v in tf_a.items())
            )
            norm_b = math.sqrt(
                sum((v * (math.log((n_docs + 1.0) / (df[t] + 1.0)) + 1.0)) ** 2 for t, v in tf_b.items())
            )
            return dot / (norm_a * norm_b + 1e-12)

        scored = sorted(
            zip(labeled_pool, doc_tfs),
            key=lambda pair: _cosine(q_tokens, pair[1]),
            reverse=True,
        )
        return [ex for ex, _ in scored[:k]]

    raise ValueError(f"Unknown example_selection_rule: {rule}")


class DecisionProgram(BaseModel):
    """A black-box decision program evolved in Stage 1.

    Captures all four evolvable components from Section 4.1:
      - system_prompt
      - context_template (generalization of user-history template)
      - example_selection_rule (plus optional pinned few-shot example IDs)
      - pre_answer_guidance
    """

    system_prompt: str
    context_template: str = ""
    example_selection_rule: ExampleSelectionRule = "none"
    num_few_shot: int = 0
    pre_answer_guidance: str = ""
    pinned_example_ids: list[str] = Field(default_factory=list)
    round_discovered: int = 0
    seed: int = 0
    parent_hash: str | None = None
    dev_macro_accuracy: float | None = None
    is_baseline: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)

    def normalized_hash(self) -> str:
        """Compute canonical 16-hex-char SHA-256 hash for strict portfolio deduplication."""
        canonical = {
            "system_prompt": _normalize_text(self.system_prompt),
            "context_template": _normalize_text(self.context_template),
            "example_selection_rule": self.example_selection_rule,
            "num_few_shot": self.num_few_shot if self.example_selection_rule != "none" else 0,
            "pre_answer_guidance": _normalize_text(self.pre_answer_guidance),
            "pinned_example_ids": sorted(self.pinned_example_ids),
        }
        payload = json.dumps(canonical, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def render_messages(
        self,
        example: DecisionExample,
        task: TaskAdapter,
        demo_pool: Sequence[DecisionExample] | None = None,
    ) -> list[dict[str, str]]:
        """Render chat messages for executing this program on a black-box LLM."""
        messages: list[dict[str, str]] = [{"role": "system", "content": self.system_prompt}]

        # Optional few-shot demonstrations drawn from D_L^fit
        demos: list[DecisionExample] = []
        if demo_pool:
            if self.pinned_example_ids:
                by_id = {ex.example_id: ex for ex in demo_pool if ex.label is not None}
                demos = [by_id[eid] for eid in self.pinned_example_ids if eid in by_id]
            elif self.example_selection_rule != "none" and self.num_few_shot > 0:
                demos = select_few_shot_examples(
                    query=example,
                    pool=demo_pool,
                    rule=self.example_selection_rule,
                    k=self.num_few_shot,
                    seed=self.seed,
                )

        for demo in demos:
            if demo.label is None:
                continue
            demo_user = task.format_user_prompt(
                demo,
                context_template=self.context_template or None,
                pre_answer_guidance=self.pre_answer_guidance or None,
            )
            messages.append({"role": "user", "content": demo_user})
            messages.append({"role": "assistant", "content": task.choice_label(demo.label)})

        user_prompt = task.format_user_prompt(
            example,
            context_template=self.context_template or None,
            pre_answer_guidance=self.pre_answer_guidance or None,
        )
        messages.append({"role": "user", "content": user_prompt})
        return messages

    @classmethod
    def baseline(cls, task: TaskAdapter) -> DecisionProgram:
        """Construct the unmodified baseline program P_0."""
        return cls(
            system_prompt=task.default_system_prompt(),
            context_template="",
            example_selection_rule="none",
            num_few_shot=0,
            pre_answer_guidance="",
            round_discovered=0,
            seed=0,
            is_baseline=True,
        )
