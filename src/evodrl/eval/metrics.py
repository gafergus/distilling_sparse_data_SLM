"""Evaluation metrics, TTA-K candidate permutation averaging, and paired cluster bootstrap.

Implements the paper's exact evaluation protocol (Section 5):
  - Macro Hit@1 across domains under original candidate order (and optional TTA-K)
  - Entity-deduplicated evaluation (Dedup)
  - Paired 95% confidence intervals via B=10,000 within-domain entity-cluster bootstrap
    resamples after averaging matched seeds.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel, Field

from evodrl.core.formatting import AnswerOnlyFormatter
from evodrl.core.schema import DecisionExample, unpermute_distribution
from evodrl.core.splitting import deduplicate_eval_by_entity
from evodrl.core.tasks import TaskAdapter
from evodrl.stage2.student import ChoiceStudentModel


class EvaluationResult(BaseModel):
    """Per-model evaluation metrics and per-example hit scores."""

    macro_hit1: float
    micro_hit1: float
    mean_nll: float
    num_examples: int
    per_domain_hit1: dict[str, float] = Field(default_factory=dict)
    dedup_macro_hit1: float | None = None
    dedup_num_examples: int | None = None
    per_example_hits: dict[str, float] = Field(default_factory=dict)
    per_example_preds: dict[str, int] = Field(default_factory=dict)


class BootstrapComparison(BaseModel):
    """Paired within-domain entity-cluster bootstrap result comparing Model B vs Model A."""

    mean_a: float
    mean_b: float
    delta: float
    ci_low: float
    ci_high: float
    p_value: float
    num_resamples: int
    num_domains: int
    num_clusters: int


def _score_predictions(
    examples: Sequence[DecisionExample],
    probs_list: Sequence[Sequence[float]],
) -> tuple[float, float, float, dict[str, float], dict[str, float], dict[str, int]]:
    by_dom: dict[str, list[float]] = defaultdict(list)
    hits_map: dict[str, float] = {}
    preds_map: dict[str, int] = {}
    nlls: list[float] = []

    for ex, probs in zip(examples, probs_list):
        if ex.label is None:
            continue
        pred = int(np.argmax(probs))
        hit = 1.0 if pred == ex.label else 0.0
        by_dom[ex.domain].append(hit)
        hits_map[ex.example_id] = hit
        preds_map[ex.example_id] = pred
        p_true = max(1e-12, float(probs[ex.label]))
        nlls.append(-math.log(p_true))

    per_dom = {d: sum(v) / len(v) for d, v in sorted(by_dom.items())}
    macro = sum(per_dom.values()) / max(1, len(per_dom))
    micro = sum(hits_map.values()) / max(1, len(hits_map))
    mean_nll = sum(nlls) / max(1, len(nlls))
    return macro, micro, mean_nll, per_dom, hits_map, preds_map


def evaluate_student(
    student: ChoiceStudentModel,
    examples: Sequence[DecisionExample],
    task: TaskAdapter,
    system_prompt: str | None = None,
    batch_size: int = 32,
    max_seq_len: int = 2048,
    tta_permutations: int = 0,
    tta_seed: int = 0,
    train_examples_for_dedup: Sequence[DecisionExample] | None = None,
) -> EvaluationResult:
    """Evaluate a compact student on labeled examples (with optional TTA-K and Dedup)."""
    labeled = [ex for ex in examples if ex.label is not None]
    if not labeled:
        return EvaluationResult(macro_hit1=0.0, micro_hit1=0.0, mean_nll=0.0, num_examples=0)

    formatter = AnswerOnlyFormatter(
        task=task,
        tokenizer=student.tokenizer,
        system_prompt=system_prompt,
        max_seq_len=max_seq_len,
    )

    if tta_permutations <= 1:
        probs_list = student.predict_probabilities(labeled, formatter, batch_size=batch_size)
    else:
        rng = random.Random(tta_seed)
        accum = [np.zeros(ex.num_candidates, dtype=np.float64) for ex in labeled]
        for p_idx in range(tta_permutations):
            perm_examples = []
            perms = []
            for ex in labeled:
                if p_idx == 0:
                    perm = list(range(ex.num_candidates))
                    perm_ex = ex
                else:
                    perm_ex, perm = ex.permute_candidates(rng=rng)
                perm_examples.append(perm_ex)
                perms.append(perm)
            p_probs = student.predict_probabilities(perm_examples, formatter, batch_size=batch_size)
            for i, (pp, perm) in enumerate(zip(p_probs, perms)):
                accum[i] += np.asarray(unpermute_distribution(pp, perm), dtype=np.float64)
        probs_list = [(a / float(tta_permutations)).tolist() for a in accum]

    macro, micro, mean_nll, per_dom, hits_map, preds_map = _score_predictions(labeled, probs_list)

    dedup_macro: float | None = None
    dedup_n: int | None = None
    if train_examples_for_dedup is not None:
        dedup_exs = deduplicate_eval_by_entity(labeled, train_examples_for_dedup)
        dedup_ids = {ex.example_id for ex in dedup_exs}
        dedup_n = len(dedup_exs)
        if dedup_exs:
            by_dom_d: dict[str, list[float]] = defaultdict(list)
            for ex in dedup_exs:
                if ex.example_id in dedup_ids:
                    by_dom_d[ex.domain].append(hits_map[ex.example_id])
            dedup_macro = sum(sum(v) / len(v) for v in by_dom_d.values()) / len(by_dom_d)

    return EvaluationResult(
        macro_hit1=macro,
        micro_hit1=micro,
        mean_nll=mean_nll,
        num_examples=len(labeled),
        per_domain_hit1=per_dom,
        dedup_macro_hit1=dedup_macro,
        dedup_num_examples=dedup_n,
        per_example_hits=hits_map,
        per_example_preds=preds_map,
    )


def paired_cluster_bootstrap(
    examples: Sequence[DecisionExample],
    hits_a_per_seed: Sequence[dict[str, float]],
    hits_b_per_seed: Sequence[dict[str, float]],
    num_resamples: int = 10000,
    seed: int = 42,
) -> BootstrapComparison:
    """Paired within-domain entity-cluster bootstrap (Section 5).

    Averages matched seeds per example, groups examples by (domain, entity_id),
    and resamples entity clusters with replacement within each domain B times.
    Returns mean_a, mean_b, delta = mean_b - mean_a, 95% CI, and two-sided p-value.
    """
    if len(hits_a_per_seed) != len(hits_b_per_seed) or not hits_a_per_seed:
        raise ValueError("hits_a_per_seed and hits_b_per_seed must be non-empty and matched in length")

    n_seeds = float(len(hits_a_per_seed))
    # Build per-domain cluster arrays: domain -> list of (sum_a, sum_b, count)
    dom_clusters: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0, 0.0]))

    for ex in examples:
        eid = ex.example_id
        if any(eid not in ha for ha in hits_a_per_seed) or any(eid not in hb for hb in hits_b_per_seed):
            continue
        avg_a = sum(ha[eid] for ha in hits_a_per_seed) / n_seeds
        avg_b = sum(hb[eid] for hb in hits_b_per_seed) / n_seeds
        cluster_key = ex.entity_id if ex.entity_id is not None else f"__ex__{eid}"
        acc = dom_clusters[ex.domain][cluster_key]
        acc[0] += avg_a
        acc[1] += avg_b
        acc[2] += 1.0

    domains = sorted(dom_clusters.keys())
    if not domains:
        return BootstrapComparison(
            mean_a=0.0,
            mean_b=0.0,
            delta=0.0,
            ci_low=0.0,
            ci_high=0.0,
            p_value=1.0,
            num_resamples=num_resamples,
            num_domains=0,
            num_clusters=0,
        )

    # Observed point estimates (macro across domains)
    obs_dom_a = []
    obs_dom_b = []
    dom_arrays: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    total_clusters = 0

    for d in domains:
        clusters = list(dom_clusters[d].values())
        total_clusters += len(clusters)
        a_arr = np.array([c[0] for c in clusters], dtype=np.float64)
        b_arr = np.array([c[1] for c in clusters], dtype=np.float64)
        n_arr = np.array([c[2] for c in clusters], dtype=np.float64)
        dom_arrays.append((a_arr, b_arr, n_arr))
        obs_dom_a.append(float(a_arr.sum() / n_arr.sum()))
        obs_dom_b.append(float(b_arr.sum() / n_arr.sum()))

    mean_a = float(np.mean(obs_dom_a))
    mean_b = float(np.mean(obs_dom_b))
    obs_delta = mean_b - mean_a

    # Vectorized within-domain cluster bootstrap
    rng = np.random.default_rng(seed)
    boot_deltas = np.zeros(num_resamples, dtype=np.float64)

    for a_arr, b_arr, n_arr in dom_arrays:
        k = len(a_arr)
        idx = rng.integers(0, k, size=(num_resamples, k))
        sum_a = a_arr[idx].sum(axis=1)
        sum_b = b_arr[idx].sum(axis=1)
        sum_n = n_arr[idx].sum(axis=1)
        boot_deltas += (sum_b - sum_a) / sum_n

    boot_deltas /= float(len(domains))

    ci_low = float(np.percentile(boot_deltas, 2.5))
    ci_high = float(np.percentile(boot_deltas, 97.5))
    p_le = float(np.mean(boot_deltas <= 0.0))
    p_ge = float(np.mean(boot_deltas >= 0.0))
    p_val = min(1.0, 2.0 * min(p_le, p_ge))

    return BootstrapComparison(
        mean_a=mean_a,
        mean_b=mean_b,
        delta=obs_delta,
        ci_low=ci_low,
        ci_high=ci_high,
        p_value=p_val,
        num_resamples=num_resamples,
        num_domains=len(domains),
        num_clusters=total_clusters,
    )
