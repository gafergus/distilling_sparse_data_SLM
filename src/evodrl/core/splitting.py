"""Dataset splitting, strict entity-disjoint gold isolation, and lightweight data hygiene.

Implements the paper's Gold Isolation protocols (Section 4.2):
  - pure_pseudo: D_L^sft = empty, D_L^rl = D_L^fit
  - split_gold:  domain-stratified, entity-disjoint (e.g., user-disjoint) partition
                 of D_L^fit into D_L^sft and D_L^rl with verified ZERO entity overlap.
  - all_gold:    D_L^sft = D_L^fit, D_L^rl = D_L^fit (ablation/baseline).
"""

from __future__ import annotations

import hashlib
import random
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from evodrl.core.schema import DecisionExample


@dataclass
class GoldIsolationSplit:
    """Result of partitioning D_L^fit into Stage 2 SFT gold and Stage 3 RL gold."""

    mode: str
    sft_gold: list[DecisionExample]
    rl_gold: list[DecisionExample]
    sft_entities: set[str]
    rl_entities: set[str]

    @property
    def entity_overlap(self) -> set[str]:
        return self.sft_entities & self.rl_entities


def _group_by_entity(examples: Sequence[DecisionExample]) -> list[tuple[str, list[DecisionExample]]]:
    """Group examples by entity_id (falling back to example_id when entity_id is None)."""
    groups: dict[str, list[DecisionExample]] = defaultdict(list)
    for ex in examples:
        key = ex.entity_id if ex.entity_id is not None else f"__ex__{ex.example_id}"
        groups[key].append(ex)
    return list(groups.items())


def split_labeled_data(
    examples: Sequence[DecisionExample],
    dev_fraction: float = 0.2,
    seed: int = 0,
    entity_disjoint: bool = True,
) -> tuple[list[DecisionExample], list[DecisionExample]]:
    """Split labeled set D_L into (D_L^fit, D_L^dev), stratified by domain."""
    if not (0.0 < dev_fraction < 1.0):
        raise ValueError(f"dev_fraction must be in (0, 1), got {dev_fraction}")

    rng = random.Random(seed)
    if not entity_disjoint:
        by_domain: dict[str, list[DecisionExample]] = defaultdict(list)
        for ex in examples:
            by_domain[ex.domain].append(ex)
        fit, dev = [], []
        for dom in sorted(by_domain):
            items = list(by_domain[dom])
            rng.shuffle(items)
            n_dev = max(1, round(len(items) * dev_fraction))
            dev.extend(items[:n_dev])
            fit.extend(items[n_dev:])
        return fit, dev

    # Entity-disjoint stratified assignment using greedy domain-quota balancing
    entity_groups = _group_by_entity(examples)
    rng.shuffle(entity_groups)
    # Sort larger entity groups first for tighter quota balancing
    entity_groups.sort(key=lambda kv: len(kv[1]), reverse=True)

    domain_totals: dict[str, int] = defaultdict(int)
    for ex in examples:
        domain_totals[ex.domain] += 1
    domain_dev_targets = {d: cnt * dev_fraction for d, cnt in domain_totals.items()}
    domain_dev_counts: dict[str, int] = defaultdict(int)

    fit_out: list[DecisionExample] = []
    dev_out: list[DecisionExample] = []
    total_target_dev = len(examples) * dev_fraction

    for _, group in entity_groups:
        # Compute how much putting this entity in dev reduces domain quota deficit
        dom_counts: dict[str, int] = defaultdict(int)
        for ex in group:
            dom_counts[ex.domain] += 1

        deficit_if_dev = 0.0
        deficit_if_fit = 0.0
        for d, k in dom_counts.items():
            cur = domain_dev_counts[d]
            tgt = domain_dev_targets[d]
            deficit_if_dev += abs((cur + k) - tgt)
            deficit_if_fit += abs(cur - tgt)

        if deficit_if_dev < deficit_if_fit or (
            deficit_if_dev == deficit_if_fit and len(dev_out) < total_target_dev
        ):
            dev_out.extend(group)
            for d, k in dom_counts.items():
                domain_dev_counts[d] += k
        else:
            fit_out.extend(group)

    return fit_out, dev_out


def create_gold_isolation_split(
    fit_examples: Sequence[DecisionExample],
    mode: str = "split_gold",
    sft_fraction: float = 0.5,
    seed: int = 0,
) -> GoldIsolationSplit:
    """Partition D_L^fit into (D_L^sft, D_L^rl) according to the gold isolation protocol.

    Args:
        fit_examples: Training labeled set D_L^fit.
        mode: One of 'pure_pseudo', 'split_gold', 'all_gold', 'gold_only', 'soft_kd'.
        sft_fraction: Target fraction of rows for Stage 2 SFT in 'split_gold' mode (default 0.5).
        seed: Fixed split seed (paper uses seed=0).
    """
    fit_list = list(fit_examples)

    if mode in ("pure_pseudo", "soft_kd"):
        rl_entities = {ex.entity_id for ex in fit_list if ex.entity_id is not None}
        return GoldIsolationSplit(
            mode=mode,
            sft_gold=[],
            rl_gold=fit_list,
            sft_entities=set(),
            rl_entities=rl_entities,
        )

    if mode in ("all_gold", "gold_only"):
        ents = {ex.entity_id for ex in fit_list if ex.entity_id is not None}
        return GoldIsolationSplit(
            mode=mode,
            sft_gold=fit_list,
            rl_gold=fit_list,
            sft_entities=ents,
            rl_entities=ents,
        )

    if mode != "split_gold":
        raise ValueError(f"Unknown gold isolation mode: {mode}")

    # Entity-disjoint domain-quota stratified split
    rl_gold, sft_gold = split_labeled_data(
        fit_list,
        dev_fraction=sft_fraction,
        seed=seed,
        entity_disjoint=True,
    )
    sft_entities = {ex.entity_id for ex in sft_gold if ex.entity_id is not None}
    rl_entities = {ex.entity_id for ex in rl_gold if ex.entity_id is not None}

    overlap = sft_entities & rl_entities
    if overlap:
        raise RuntimeError(
            f"Gold isolation invariant violated: {len(overlap)} overlapping entities!"
        )

    return GoldIsolationSplit(
        mode="split_gold",
        sft_gold=sft_gold,
        rl_gold=rl_gold,
        sft_entities=sft_entities,
        rl_entities=rl_entities,
    )


def deduplicate_eval_by_entity(
    eval_examples: Sequence[DecisionExample],
    train_examples: Sequence[DecisionExample],
) -> list[DecisionExample]:
    """Remove any evaluation rows whose entity_id overlaps with training (Dedup metric)."""
    train_entities = {ex.entity_id for ex in train_examples if ex.entity_id is not None}
    if not train_entities:
        return list(eval_examples)
    return [
        ex
        for ex in eval_examples
        if ex.entity_id is None or ex.entity_id not in train_entities
    ]


class DataSanitizer:
    """Lightweight dataset hygiene utility (reusing clean filtering ideas from instruct_sft).

    Filters empty/corrupted contexts, exact duplicates, and excessive template artifact markers
    without requiring heavy external ML models at import time.
    """

    DEFAULT_TEMPLATE_MARKERS = (
        r"\{\{.*?\}\}",
        r"\[\[.*?\]\]",
        r"\$\{.*?\}",
        r"<<.*?>>",
    )

    def __init__(
        self,
        min_context_chars: int = 3,
        max_template_markers: int = 5,
        deduplicate_exact: bool = True,
    ) -> None:
        self.min_context_chars = min_context_chars
        self.max_template_markers = max_template_markers
        self.deduplicate_exact = deduplicate_exact
        self._patterns = [re.compile(p) for p in self.DEFAULT_TEMPLATE_MARKERS]

    def _fingerprint(self, ex: DecisionExample) -> str:
        payload = f"{ex.context}\x1f" + "\x1e".join(ex.candidates)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def clean(self, examples: Sequence[DecisionExample]) -> list[DecisionExample]:
        cleaned: list[DecisionExample] = []
        seen: set[str] = set()
        for ex in examples:
            if len(ex.context.strip()) < self.min_context_chars:
                continue
            if any(not c.strip() for c in ex.candidates):
                continue
            marker_count = sum(len(p.findall(ex.context)) for p in self._patterns)
            if marker_count > self.max_template_markers:
                continue
            if self.deduplicate_exact:
                fp = self._fingerprint(ex)
                if fp in seen:
                    continue
                seen.add(fp)
            cleaned.append(ex)
        return cleaned
