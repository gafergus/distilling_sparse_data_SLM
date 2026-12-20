"""High-level end-to-end EvoDRL pipeline orchestrator (Stages 1 -> 2 -> 3 -> Eval)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from evodrl.core.config import EvoDRLConfig
from evodrl.core.llm_backend import LLMBackend, build_llm_backend
from evodrl.core.schema import DecisionExample, load_examples_jsonl
from evodrl.core.splitting import create_gold_isolation_split, split_labeled_data
from evodrl.core.tasks import RewardFn, build_task_adapter
from evodrl.eval.diagnostics import CandidateShortcutReport, candidate_only_shortcut_check
from evodrl.eval.metrics import (
    BootstrapComparison,
    EvaluationResult,
    evaluate_student,
    paired_cluster_bootstrap,
)
from evodrl.stage1.annotate import (
    AnnotationBundle,
    PortfolioAnnotator,
    load_hard_stream,
    load_unlabeled_supervision,
)
from evodrl.stage1.evolve import EvolutionResult, PortfolioEvolver
from evodrl.stage2.distill import Stage2Distiller, Stage2Result
from evodrl.stage2.student import ChoiceStudentModel
from evodrl.stage3.anchors import build_self_ensemble_supervision
from evodrl.stage3.reinforce import Stage3Reinforcer, Stage3Result


class PipelineSummary(BaseModel):
    """Complete summary of an end-to-end 3-stage EvoDRL run."""

    experiment_name: str
    num_teachers: int
    oracle_headroom_macro: float
    stage2_mode: str
    stage3_algorithm: str
    stage3_anchor: str
    stage2_macro_mean: float
    stage2_macro_sd: float
    stage3_macro_mean: float
    stage3_macro_sd: float
    stage3_vs_stage2_bootstrap: BootstrapComparison | None = None
    candidate_shortcut_report: CandidateShortcutReport | None = None
    stage2_checkpoints: list[str] = Field(default_factory=list)
    stage3_checkpoints: list[str] = Field(default_factory=list)


class EvoDRLPipeline:
    """Orchestrates Stage 1 (Evolve), Stage 2 (Distill), Stage 3 (Reinforce), and Eval."""

    def __init__(
        self,
        config: EvoDRLConfig,
        llm_backend: LLMBackend | None = None,
        reward_fn: RewardFn | None = None,
        device: str | None = None,
    ) -> None:
        self.config = config
        self.task = build_task_adapter(config.task)
        self.llm_backend = llm_backend
        self.reward_fn = reward_fn
        self.device = device
        self.out_dir = Path(config.output_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def _get_backend(self) -> LLMBackend:
        if self.llm_backend is None:
            self.llm_backend = build_llm_backend(self.config.stage1.llm)
        return self.llm_backend

    def run(
        self,
        fit_examples: Sequence[DecisionExample] | None = None,
        dev_examples: Sequence[DecisionExample] | None = None,
        unlabeled_examples: Sequence[DecisionExample] | None = None,
        eval_examples: Sequence[DecisionExample] | None = None,
    ) -> PipelineSummary:
        """Execute the full EvoDRL pipeline end to end."""
        # 0. Load datasets from paths if not passed directly
        if fit_examples is None or dev_examples is None:
            if self.config.labeled_fit_path and self.config.labeled_dev_path:
                fit_examples = load_examples_jsonl(self.config.labeled_fit_path)
                dev_examples = load_examples_jsonl(self.config.labeled_dev_path)
            elif self.config.labeled_all_path:
                all_labeled = load_examples_jsonl(self.config.labeled_all_path)
                fit_examples, dev_examples = split_labeled_data(
                    all_labeled,
                    dev_fraction=self.config.dev_fraction,
                    seed=self.config.stage2.split_seed,
                    entity_disjoint=True,
                )
            else:
                raise ValueError("Provide labeled examples via arguments or config paths")

        if unlabeled_examples is None:
            if not self.config.unlabeled_path:
                raise ValueError("Provide unlabeled_examples or config.unlabeled_path")
            unlabeled_examples = load_examples_jsonl(self.config.unlabeled_path)

        if eval_examples is None and self.config.eval_path:
            eval_examples = load_examples_jsonl(self.config.eval_path)

        # 1. Stage 1: Evolve teacher portfolio & uniformly annotate D_U
        stage1_dir = self.out_dir / "stage1"
        evolver = PortfolioEvolver(self._get_backend(), self.task, self.config.stage1)
        evo_res: EvolutionResult = evolver.evolve(fit_examples, dev_examples)
        evo_res.save(stage1_dir)

        annotator = PortfolioAnnotator(self._get_backend(), self.task, self.config.stage1)
        bundle: AnnotationBundle = annotator.annotate(
            programs=evo_res.programs,
            unlabeled_examples=unlabeled_examples,
            demo_pool=fit_examples,
            output_dir=stage1_dir,
            dev_examples=dev_examples,
            dev_predictions=evo_res.dev_predictions,
        )
        hard_stream = load_hard_stream(bundle.hard_stream_path)
        supervision_map = load_unlabeled_supervision(bundle.supervision_path)

        # 2. Enforce Gold Isolation split between Stage 2 and Stage 3
        gold_split = create_gold_isolation_split(
            fit_examples=fit_examples,
            mode=self.config.stage2.mode,
            sft_fraction=self.config.stage2.sft_gold_fraction,
            seed=self.config.stage2.split_seed,
        )

        # 3. Stage 2: Multi-seed Hard-Stream Distillation
        stage2_results: list[Stage2Result] = []
        stage2_evals: list[EvaluationResult] = []
        for seed in self.config.stage2.seeds:
            student = ChoiceStudentModel.from_pretrained(
                self.config.stage2.model_name_or_path,
                device=self.device,
                bf16=self.config.stage2.bf16,
                use_lora=self.config.stage2.use_lora,
                lora_r=self.config.stage2.lora_r,
                lora_alpha=self.config.stage2.lora_alpha,
                enable_latent_routing=self.config.stage2.enable_latent_routing,
                num_strategy_tags=self.config.stage2.num_strategy_tags,
            )
            distiller = Stage2Distiller(
                student=student,
                task=self.task,
                config=self.config.stage2,
                system_prompt=self.task.default_system_prompt(),
            )
            s2_res = distiller.train(
                output_dir=self.out_dir / "stage2" / f"seed_{seed}",
                seed=seed,
                sft_gold=gold_split.sft_gold,
                unlabeled_examples=unlabeled_examples,
                hard_stream=hard_stream,
                supervision_map=supervision_map,
            )
            stage2_results.append(s2_res)
            if eval_examples:
                ev = evaluate_student(
                    student,
                    eval_examples,
                    self.task,
                    batch_size=self.config.eval.batch_size,
                    max_seq_len=self.config.stage2.max_seq_len,
                    tta_permutations=self.config.eval.tta_permutations,
                    train_examples_for_dedup=fit_examples if self.config.eval.run_dedup_eval else None,
                )
                stage2_evals.append(ev)

        # 4. Stage 3: Teacher-Anchored Few-Shot RL
        # If anchor_type == 'self_ensemble_mix', first run Round-1 Vote-KL RL, build blind D_U q_mix, then Round-2 RL!
        active_supervision = supervision_map
        if self.config.stage3.anchor_type == "self_ensemble_mix":
            r1_cfg = self.config.stage3.model_copy(update={"anchor_type": "smoothed_votes"})
            r1_ckpts: list[str] = []
            for s2_res in stage2_results:
                s2_student = ChoiceStudentModel.from_pretrained(
                    s2_res.checkpoint_dir,
                    device=self.device,
                    bf16=self.config.stage3.bf16,
                )
                reinforcer_r1 = Stage3Reinforcer(
                    student=s2_student,
                    task=self.task,
                    config=r1_cfg,
                    reward_fn=self.reward_fn,
                    max_seq_len=self.config.stage2.max_seq_len,
                )
                r1_res = reinforcer_r1.train(
                    rl_gold=gold_split.rl_gold,
                    unlabeled_examples=unlabeled_examples,
                    supervision_map=supervision_map,
                    output_dir=self.out_dir / "stage3_round1" / f"seed_{s2_res.seed}",
                    seed=s2_res.seed,
                )
                r1_ckpts.append(r1_res.checkpoint_dir)

            active_supervision = build_self_ensemble_supervision(
                checkpoint_dirs=r1_ckpts,
                unlabeled_examples=unlabeled_examples,
                base_supervision=supervision_map,
                task=self.task,
                base_anchor="smoothed_votes",
                mix_weight=self.config.stage3.self_ensemble_mix_weight,
                batch_size=self.config.eval.batch_size,
                max_seq_len=self.config.stage2.max_seq_len,
                device=self.device,
                output_path=self.out_dir / "stage3_round1" / "self_ensemble_supervision.jsonl",
            )

        stage3_results: list[Stage3Result] = []
        stage3_evals: list[EvaluationResult] = []
        shortcut_report: CandidateShortcutReport | None = None

        for idx, s2_res in enumerate(stage2_results):
            student = ChoiceStudentModel.from_pretrained(
                s2_res.checkpoint_dir,
                device=self.device,
                bf16=self.config.stage3.bf16,
            )
            reinforcer = Stage3Reinforcer(
                student=student,
                task=self.task,
                config=self.config.stage3,
                reward_fn=self.reward_fn,
                max_seq_len=self.config.stage2.max_seq_len,
            )
            s3_res = reinforcer.train(
                rl_gold=gold_split.rl_gold,
                unlabeled_examples=unlabeled_examples,
                supervision_map=active_supervision,
                output_dir=self.out_dir / "stage3" / f"seed_{s2_res.seed}",
                seed=s2_res.seed,
            )
            stage3_results.append(s3_res)

            if eval_examples:
                ev = evaluate_student(
                    student,
                    eval_examples,
                    self.task,
                    batch_size=self.config.eval.batch_size,
                    max_seq_len=self.config.stage2.max_seq_len,
                    tta_permutations=self.config.eval.tta_permutations,
                    train_examples_for_dedup=fit_examples if self.config.eval.run_dedup_eval else None,
                )
                stage3_evals.append(ev)
                if idx == 0 and self.config.eval.run_candidate_only_diagnostic:
                    shortcut_report = candidate_only_shortcut_check(
                        student=student,
                        dev_examples=dev_examples,
                        eval_examples=eval_examples,
                        task=self.task,
                        batch_size=self.config.eval.batch_size,
                        max_seq_len=self.config.stage2.max_seq_len,
                    )

        # 5. Aggregate 3-seed means, SDs, and paired within-domain cluster bootstrap
        s2_scores = [e.macro_hit1 for e in stage2_evals]
        s3_scores = [e.macro_hit1 for e in stage3_evals]
        s2_mean = float(np.mean(s2_scores)) if s2_scores else 0.0
        s2_sd = float(np.std(s2_scores, ddof=1)) if len(s2_scores) > 1 else 0.0
        s3_mean = float(np.mean(s3_scores)) if s3_scores else 0.0
        s3_sd = float(np.std(s3_scores, ddof=1)) if len(s3_scores) > 1 else 0.0

        bootstrap_res: BootstrapComparison | None = None
        if eval_examples and stage2_evals and stage3_evals:
            bootstrap_res = paired_cluster_bootstrap(
                examples=eval_examples,
                hits_a_per_seed=[e.per_example_hits for e in stage2_evals],
                hits_b_per_seed=[e.per_example_hits for e in stage3_evals],
                num_resamples=self.config.eval.bootstrap_resamples,
                seed=self.config.eval.bootstrap_seed,
            )

        summary = PipelineSummary(
            experiment_name=self.config.experiment_name,
            num_teachers=len(evo_res.programs),
            oracle_headroom_macro=evo_res.oracle_metrics.headroom_macro,
            stage2_mode=self.config.stage2.mode,
            stage3_algorithm=self.config.stage3.algorithm,
            stage3_anchor=self.config.stage3.anchor_type,
            stage2_macro_mean=s2_mean,
            stage2_macro_sd=s2_sd,
            stage3_macro_mean=s3_mean,
            stage3_macro_sd=s3_sd,
            stage3_vs_stage2_bootstrap=bootstrap_res,
            candidate_shortcut_report=shortcut_report,
            stage2_checkpoints=[r.checkpoint_dir for r in stage2_results],
            stage3_checkpoints=[r.checkpoint_dir for r in stage3_results],
        )
        (self.out_dir / "pipeline_summary.json").write_text(
            summary.model_dump_json(indent=2), encoding="utf-8"
        )
        return summary
