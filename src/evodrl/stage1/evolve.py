"""Stage 1 (Evolve): Self-evolving black-box teacher portfolio search (AutoResearch loop).

Uses sparse labeled feedback (D_L^fit + D_L^dev) to evolve a hash-deduplicated portfolio
E = {E_1, ..., E_K} of strategy teachers executed by a frozen black-box LLM.
Retains ALL distinct programs discovered across rounds and seeds (including P_0 and T*)
rather than discarding non-winners, preserving cross-context complementarity.
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from pydantic import BaseModel, Field

from evodrl.core.config import Stage1Config
from evodrl.core.llm_backend import LLMBackend
from evodrl.core.schema import DecisionExample
from evodrl.core.tasks import TaskAdapter
from evodrl.stage1.program import DecisionProgram, ExampleSelectionRule


class PortfolioOracleMetrics(BaseModel):
    """Portfolio complementarity diagnostics (Equation 1)."""

    num_teachers: int
    best_single_macro: float
    best_single_micro: float
    oracle_macro: float
    oracle_micro: float
    headroom_macro: float
    headroom_micro: float
    majority_vote_macro: float
    best_teacher_hash: str
    per_teacher_macro: dict[str, float] = Field(default_factory=dict)


class EvolutionResult(BaseModel):
    """Output of Stage 1 portfolio evolution."""

    programs: list[DecisionProgram]
    baseline_hash: str
    champion_hash: str
    oracle_metrics: PortfolioOracleMetrics
    dev_predictions: dict[str, dict[str, int | None]]  # teacher_hash -> {example_id: pred}

    def save(self, output_dir: str | Path) -> Path:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        path = out / "portfolio.json"
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> EvolutionResult:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


def _macro_accuracy(examples: Sequence[DecisionExample], preds: dict[str, int | None]) -> float:
    by_dom: dict[str, list[float]] = defaultdict(list)
    for ex in examples:
        if ex.label is None:
            continue
        p = preds.get(ex.example_id)
        by_dom[ex.domain].append(1.0 if p == ex.label else 0.0)
    if not by_dom:
        return 0.0
    return sum(sum(v) / len(v) for v in by_dom.values()) / len(by_dom)


def compute_portfolio_oracle_metrics(
    dev_examples: Sequence[DecisionExample],
    dev_predictions: dict[str, dict[str, int | None]],
) -> PortfolioOracleMetrics:
    """Compute Best, Oracle, Headroom H = Oracle - Best, and unweighted majority vote."""
    labeled = [ex for ex in dev_examples if ex.label is not None]
    teacher_hashes = list(dev_predictions.keys())
    if not labeled or not teacher_hashes:
        return PortfolioOracleMetrics(
            num_teachers=len(teacher_hashes),
            best_single_macro=0.0,
            best_single_micro=0.0,
            oracle_macro=0.0,
            oracle_micro=0.0,
            headroom_macro=0.0,
            headroom_micro=0.0,
            majority_vote_macro=0.0,
            best_teacher_hash=teacher_hashes[0] if teacher_hashes else "",
        )

    per_teacher_macro: dict[str, float] = {}
    per_teacher_micro: dict[str, float] = {}
    for th in teacher_hashes:
        preds = dev_predictions[th]
        per_teacher_macro[th] = _macro_accuracy(labeled, preds)
        hits = [1.0 if preds.get(ex.example_id) == ex.label else 0.0 for ex in labeled]
        per_teacher_micro[th] = sum(hits) / len(hits)

    best_hash = max(teacher_hashes, key=lambda h: per_teacher_macro[h])
    best_single_macro = per_teacher_macro[best_hash]
    best_single_micro = per_teacher_micro[best_hash]

    # Per-instance Oracle: max_k u_k(x)
    oracle_by_dom: dict[str, list[float]] = defaultdict(list)
    oracle_hits: list[float] = []
    vote_preds: dict[str, int | None] = {}

    for ex in labeled:
        hit_any = any(dev_predictions[th].get(ex.example_id) == ex.label for th in teacher_hashes)
        val = 1.0 if hit_any else 0.0
        oracle_hits.append(val)
        oracle_by_dom[ex.domain].append(val)

        counts = [0] * ex.num_candidates
        for th in teacher_hashes:
            p = dev_predictions[th].get(ex.example_id)
            if p is not None and 0 <= p < ex.num_candidates:
                counts[p] += 1
        vote_preds[ex.example_id] = max(range(ex.num_candidates), key=lambda c: counts[c]) if any(counts) else None

    oracle_macro = sum(sum(v) / len(v) for v in oracle_by_dom.values()) / len(oracle_by_dom)
    oracle_micro = sum(oracle_hits) / len(oracle_hits)
    majority_vote_macro = _macro_accuracy(labeled, vote_preds)

    return PortfolioOracleMetrics(
        num_teachers=len(teacher_hashes),
        best_single_macro=best_single_macro,
        best_single_micro=best_single_micro,
        oracle_macro=oracle_macro,
        oracle_micro=oracle_micro,
        headroom_macro=oracle_macro - best_single_macro,
        headroom_micro=oracle_micro - best_single_micro,
        majority_vote_macro=majority_vote_macro,
        best_teacher_hash=best_hash,
        per_teacher_macro=per_teacher_macro,
    )


def _extract_json_block(text: str) -> dict | None:
    """Robustly extract a JSON object from an LLM mutation response."""
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    raw = fence.group(1) if fence else text
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        return json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return None


class PortfolioEvolver:
    """Self-evolving black-box teacher portfolio search (Stage 1)."""

    MUTATION_OPERATORS = (
        "refine_system_prompt",
        "restructure_context_template",
        "evolve_example_selection",
        "refine_pre_answer_guidance",
        "crossover_top_programs",
    )

    def __init__(
        self,
        backend: LLMBackend,
        task: TaskAdapter,
        config: Stage1Config,
    ) -> None:
        self.backend = backend
        self.task = task
        self.config = config

    def evaluate_program(
        self,
        program: DecisionProgram,
        eval_examples: Sequence[DecisionExample],
        demo_pool: Sequence[DecisionExample],
    ) -> tuple[float, dict[str, int | None]]:
        """Evaluate a DecisionProgram on eval_examples using concurrent black-box calls."""
        preds: dict[str, int | None] = {}

        def _eval_one(ex: DecisionExample) -> tuple[str, int | None]:
            msgs = program.render_messages(ex, self.task, demo_pool=demo_pool)
            resp = self.backend.complete(
                msgs,
                temperature=self.config.llm.eval_temperature,
                enable_truncation_retry=True,
            )
            choice = self.task.parse_choice(resp.text, ex.num_candidates)
            return ex.example_id, choice

        max_workers = max(1, self.config.llm.max_concurrency)
        if max_workers == 1:
            for ex in eval_examples:
                eid, ch = _eval_one(ex)
                preds[eid] = ch
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = [pool.submit(_eval_one, ex) for ex in eval_examples]
                for fut in as_completed(futures):
                    eid, ch = fut.result()
                    preds[eid] = ch

        score = _macro_accuracy(eval_examples, preds)
        return score, preds

    def _propose_mutation(
        self,
        parent: DecisionProgram,
        secondary_parent: DecisionProgram | None,
        error_examples: Sequence[tuple[DecisionExample, int | None]],
        operator: str,
        round_idx: int,
        seed: int,
    ) -> DecisionProgram:
        """Ask the black-box LLM to synthesize a mutated DecisionProgram."""
        err_lines = []
        for ex, pred in error_examples[: self.config.error_sample_size]:
            true_lbl = self.task.choice_label(ex.label) if ex.label is not None else "?"
            pred_lbl = self.task.choice_label(pred) if pred is not None else "INVALID"
            snippet = ex.context[:240].replace("\n", " ")
            err_lines.append(
                f"- Domain={ex.domain} | Context='{snippet}' | Predicted={pred_lbl} | True={true_lbl}"
            )
        error_block = "\n".join(err_lines) if err_lines else "(No errors sampled)"

        secondary_block = ""
        if secondary_parent is not None:
            secondary_block = (
                f"\nSecondary parent program (dev={secondary_parent.dev_macro_accuracy:.4f}):\n"
                f"  system_prompt: {secondary_parent.system_prompt}\n"
                f"  context_template: {secondary_parent.context_template}\n"
                f"  example_selection_rule: {secondary_parent.example_selection_rule}\n"
                f"  pre_answer_guidance: {secondary_parent.pre_answer_guidance}\n"
            )

        meta_prompt = (
            "EVODRL_MUTATE_PROGRAM\n"
            f"You are evolving a decision program for task '{self.task.config.task_name}'.\n"
            f"Mutation operator: {operator} (round {round_idx}, seed {seed}).\n\n"
            f"Current parent program (dev_macro={parent.dev_macro_accuracy or 0.0:.4f}):\n"
            f"  system_prompt: {parent.system_prompt}\n"
            f"  context_template: {parent.context_template}\n"
            f"  example_selection_rule: {parent.example_selection_rule}\n"
            f"  pre_answer_guidance: {parent.pre_answer_guidance}\n"
            f"{secondary_block}\n"
            f"Recent failure cases on training feedback:\n{error_block}\n\n"
            "Propose an improved, distinct decision program as a single JSON object with keys:\n"
            '  "system_prompt": string,\n'
            '  "context_template": string (may use {context}, {domain}, {entity_id}, or empty string),\n'
            '  "example_selection_rule": one of ["none", "random", "domain_matched", "tfidf_similar", "recent"],\n'
            '  "pre_answer_guidance": string\n'
            "Return ONLY the JSON object."
        )

        resp = self.backend.complete(
            [{"role": "user", "content": meta_prompt}],
            temperature=self.config.llm.temperature,
            enable_truncation_retry=False,
        )
        parsed = _extract_json_block(resp.text)

        valid_rules: set[str] = {"none", "random", "domain_matched", "tfidf_similar", "recent"}
        if parsed is None:
            # Deterministic fallback mutation so evolution never stalls on parse errors
            rule_choices: list[ExampleSelectionRule] = [
                "none",
                "domain_matched",
                "tfidf_similar",
                "random",
            ]
            new_rule = rule_choices[(round_idx + seed) % len(rule_choices)]
            return DecisionProgram(
                system_prompt=f"{parent.system_prompt} Focus carefully on discriminative context cues (r{round_idx}s{seed}).",
                context_template=parent.context_template,
                example_selection_rule=new_rule,
                num_few_shot=self.config.num_few_shot if new_rule != "none" else 0,
                pre_answer_guidance=parent.pre_answer_guidance
                or "Evaluate every candidate against the context before choosing the single best label.",
                round_discovered=round_idx,
                seed=seed,
                parent_hash=parent.normalized_hash(),
                metadata={"operator": operator, "fallback": True},
            )

        rule_val = str(parsed.get("example_selection_rule", parent.example_selection_rule))
        if rule_val not in valid_rules:
            rule_val = "none"

        ctx_tmpl = str(parsed.get("context_template", parent.context_template))
        # Guard against invalid format placeholders
        try:
            if ctx_tmpl:
                ctx_tmpl.format(context="test", domain="test", entity_id="test")
        except (KeyError, ValueError, IndexError):
            ctx_tmpl = ""

        return DecisionProgram(
            system_prompt=str(parsed.get("system_prompt") or parent.system_prompt),
            context_template=ctx_tmpl,
            example_selection_rule=rule_val,  # type: ignore[arg-type]
            num_few_shot=self.config.num_few_shot if rule_val != "none" else 0,
            pre_answer_guidance=str(parsed.get("pre_answer_guidance", parent.pre_answer_guidance)),
            round_discovered=round_idx,
            seed=seed,
            parent_hash=parent.normalized_hash(),
            metadata={"operator": operator},
        )

    def evolve(
        self,
        fit_examples: Sequence[DecisionExample],
        dev_examples: Sequence[DecisionExample],
    ) -> EvolutionResult:
        """Run multi-round, multi-seed evolutionary search and return hash-deduplicated portfolio."""
        dev_eval = (
            list(dev_examples[: self.config.dev_eval_limit])
            if self.config.dev_eval_limit
            else list(dev_examples)
        )

        # Deduplicated registry: normalized_hash -> DecisionProgram
        portfolio: dict[str, DecisionProgram] = {}
        dev_predictions: dict[str, dict[str, int | None]] = {}

        # 1. Evaluate unmodified baseline P_0
        p0 = DecisionProgram.baseline(self.task)
        p0_hash = p0.normalized_hash()
        p0_score, p0_preds = self.evaluate_program(p0, dev_eval, demo_pool=fit_examples)
        p0.dev_macro_accuracy = p0_score
        portfolio[p0_hash] = p0
        dev_predictions[p0_hash] = p0_preds

        # 2. Multi-seed, multi-round AutoResearch search
        for seed in self.config.seeds:
            rng = random.Random(seed)
            for round_idx in range(1, self.config.num_rounds + 1):
                if self.config.max_teachers and len(portfolio) >= self.config.max_teachers:
                    break

                # Rank current programs by dev macro accuracy
                ranked = sorted(
                    portfolio.values(),
                    key=lambda p: p.dev_macro_accuracy or 0.0,
                    reverse=True,
                )
                parent = ranked[0]
                secondary = ranked[1] if len(ranked) > 1 else None

                # Collect parent's mistakes on a small sample of fit_examples for error-driven reflection
                fit_sample = list(fit_examples)
                rng.shuffle(fit_sample)
                probe_subset = fit_sample[: min(len(fit_sample), self.config.error_sample_size * 2)]
                _, probe_preds = self.evaluate_program(parent, probe_subset, demo_pool=fit_examples)
                errors = [
                    (ex, probe_preds.get(ex.example_id))
                    for ex in probe_subset
                    if ex.label is not None and probe_preds.get(ex.example_id) != ex.label
                ]

                for cand_idx in range(self.config.candidates_per_round):
                    if self.config.max_teachers and len(portfolio) >= self.config.max_teachers:
                        break
                    op = self.MUTATION_OPERATORS[
                        (round_idx * self.config.candidates_per_round + cand_idx + seed)
                        % len(self.MUTATION_OPERATORS)
                    ]
                    candidate = self._propose_mutation(
                        parent=parent,
                        secondary_parent=secondary if op == "crossover_top_programs" else None,
                        error_examples=errors,
                        operator=op,
                        round_idx=round_idx,
                        seed=seed,
                    )
                    chash = candidate.normalized_hash()
                    if chash in portfolio:
                        continue  # Strict hash deduplication

                    score, preds = self.evaluate_program(
                        candidate, dev_eval, demo_pool=fit_examples
                    )
                    candidate.dev_macro_accuracy = score
                    portfolio[chash] = candidate
                    dev_predictions[chash] = preds

        oracle_metrics = compute_portfolio_oracle_metrics(dev_eval, dev_predictions)
        ordered_programs = sorted(
            portfolio.values(),
            key=lambda p: p.dev_macro_accuracy or 0.0,
            reverse=True,
        )

        return EvolutionResult(
            programs=ordered_programs,
            baseline_hash=p0_hash,
            champion_hash=oracle_metrics.best_teacher_hash,
            oracle_metrics=oracle_metrics,
            dev_predictions=dev_predictions,
        )
