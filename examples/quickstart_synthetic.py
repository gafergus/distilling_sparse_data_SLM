"""Runnable CPU quickstart demonstrating all 3 EvoDRL stages on a synthetic general-purpose task.

Run with:
    python examples/quickstart_synthetic.py
"""

from __future__ import annotations

import random
import tempfile
from pathlib import Path

from evodrl.core.config import (
    EvalConfig,
    EvoDRLConfig,
    LLMBackendConfig,
    Stage1Config,
    Stage2Config,
    Stage3Config,
    TaskConfig,
)
from evodrl.core.llm_backend import MockLLMBackend
from evodrl.core.schema import DecisionExample
from evodrl.pipeline import EvoDRLPipeline


def make_synthetic_dataset(n: int, seed: int = 0, labeled: bool = True) -> list[DecisionExample]:
    rng = random.Random(seed)
    domains = ["finance", "clinical", "support"]
    topics = [
        ("credit fraud alert chargeback", "Escalate to Fraud Ops"),
        ("chest pain shortness of breath", "Immediate Triage"),
        ("password reset login locked", "Account Recovery"),
        ("dividend earnings guidance quarterly", "Equity Research"),
    ]
    examples: list[DecisionExample] = []
    for i in range(n):
        true_idx = i % len(topics)
        cue, _ = topics[true_idx]
        dom = domains[i % len(domains)]
        entity = f"entity_{i // 2}"
        cands = [t[1] for t in topics]
        examples.append(
            DecisionExample(
                example_id=f"{'L' if labeled else 'U'}_{seed}_{i}",
                context=f"Case #{i} ({dom}): observed signals include {cue}.",
                candidates=cands,
                label=true_idx if labeled else None,
                domain=dom,
                entity_id=entity,
            )
        )
    rng.shuffle(examples)
    return examples


def main() -> None:
    fit_ex = make_synthetic_dataset(24, seed=1, labeled=True)
    dev_ex = make_synthetic_dataset(12, seed=2, labeled=True)
    unlabeled_ex = make_synthetic_dataset(32, seed=3, labeled=False)
    eval_ex = make_synthetic_dataset(20, seed=4, labeled=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = EvoDRLConfig(
            experiment_name="synthetic_demo",
            output_dir=str(Path(tmpdir) / "out"),
            task=TaskConfig(task_type="generic", task_name="multi_domain_routing"),
            stage1=Stage1Config(
                llm=LLMBackendConfig(provider="mock", model="mock-teacher", max_concurrency=1),
                num_rounds=2,
                candidates_per_round=2,
                seeds=[0],
                laplace_alpha=0.5,
            ),
            stage2=Stage2Config(
                model_name_or_path="tiny-debug",
                mode="split_gold",
                steps=12,
                batch_size=8,
                gold_rows_per_step=2,
                pseudo_rows_per_step=6,
                learning_rate=5e-3,
                bf16=False,
                seeds=[0, 1],
            ),
            stage3=Stage3Config(
                algorithm="exact_pg",
                anchor_type="smoothed_votes",
                anchor_kl_weight=0.5,
                ref_kl_weight=1e-3,
                learning_rate=1e-3,
                prompt_batch_size=8,
                mini_batch_size=4,
                unlabeled_batch_size=8,
                max_steps=4,
                bf16=False,
            ),
            eval=EvalConfig(
                batch_size=8,
                bootstrap_resamples=500,
                run_dedup_eval=True,
                run_candidate_only_diagnostic=True,
            ),
        )

        pipeline = EvoDRLPipeline(cfg, llm_backend=MockLLMBackend(seed=0), device="cpu")
        summary = pipeline.run(
            fit_examples=fit_ex,
            dev_examples=dev_ex,
            unlabeled_examples=unlabeled_ex,
            eval_examples=eval_ex,
        )
        print(summary.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
