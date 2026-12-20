"""Stage 1->2 Unlabeled Annotation Protocol and Supervision Bundle Builder.

Implements the paper's three operational safeguards (Section 4.1):
  1. Hash deduplication (enforced via normalized_hash).
  2. Uniform full-D_U annotation (every frozen teacher labels all x in D_U).
  3. Truncation-consistent retry (4096 -> 16384 handled in LLMBackend).

Produces both complementary representations of D_U:
  - Per-teacher hard stream D_U^hard (flattened (x, y_hat_k) rows for Stage 2 SFT)
  - Per-context vote counts v(x), Laplace-smoothed vote distributions q_vote(c|x),
    and optional dev-calibrated soft targets q_calib(c|x) for Stage 2/3 ablations.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from pydantic import BaseModel
from scipy.optimize import minimize

from evodrl.core.config import Stage1Config
from evodrl.core.llm_backend import LLMBackend
from evodrl.core.schema import (
    DecisionExample,
    HardPseudoLabel,
    TeacherAnnotation,
    UnlabeledSupervision,
    compute_laplace_smoothed_votes,
    load_jsonl,
    save_jsonl,
)
from evodrl.core.tasks import TaskAdapter
from evodrl.stage1.program import DecisionProgram


def fit_dev_calibrated_weights(
    dev_examples: Sequence[DecisionExample],
    dev_predictions: dict[str, dict[str, int | None]],
    teacher_hashes: Sequence[str],
    l2_reg: float = 1.0,
) -> list[float]:
    """Fit L2-regularized positive teacher weights on D_L^dev via NLL minimization.

    Produces `q_calib(c | x)` for the paper's Stage 2 Soft-KD and Stage 3 Calib-Soft KL ablations.
    """
    k = len(teacher_hashes)
    if k == 0:
        return []
    labeled = [ex for ex in dev_examples if ex.label is not None]
    if not labeled:
        return [1.0 / k] * k

    # Build one-hot vote tensor per example: shape (N, K, C_i) handled per example
    def _nll(log_w: np.ndarray) -> float:
        w = np.exp(log_w - np.max(log_w))
        w = w / np.sum(w)
        loss = 0.0
        for ex in labeled:
            c = ex.num_candidates
            probs = np.full(c, 1e-4, dtype=np.float64)
            for idx, th in enumerate(teacher_hashes):
                p = dev_predictions.get(th, {}).get(ex.example_id)
                if p is not None and 0 <= p < c:
                    probs[p] += w[idx]
            probs /= probs.sum()
            loss -= float(np.log(probs[ex.label]))  # type: ignore[index]
        reg = 0.5 * l2_reg * float(np.sum(log_w**2))
        return loss / len(labeled) + reg

    res = minimize(_nll, np.zeros(k, dtype=np.float64), method="L-BFGS-B")
    log_w = res.x
    w = np.exp(log_w - np.max(log_w))
    w = w / np.sum(w)
    return [float(x) for x in w]


class AnnotationBundle(BaseModel):
    """Saved paths and summary statistics for Stage 1->2 supervision artifacts."""

    num_teachers: int
    num_unlabeled: int
    num_hard_rows: int
    num_retried_extended: int
    num_parse_errors: int
    teacher_hashes: list[str]
    calibrated_weights: list[float] | None = None
    hard_stream_path: str
    supervision_path: str

    def save_manifest(self, output_dir: str | Path) -> Path:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        path = out / "annotation_manifest.json"
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return path


def load_hard_stream(path: str | Path) -> list[HardPseudoLabel]:
    return [HardPseudoLabel.model_validate(r) for r in load_jsonl(path)]


def load_unlabeled_supervision(path: str | Path) -> dict[str, UnlabeledSupervision]:
    items = [UnlabeledSupervision.model_validate(r) for r in load_jsonl(path)]
    return {item.example_id: item for item in items}


def save_unlabeled_supervision(
    supervision: Sequence[UnlabeledSupervision] | dict[str, UnlabeledSupervision],
    path: str | Path,
) -> None:
    items = list(supervision.values()) if isinstance(supervision, dict) else list(supervision)
    save_jsonl(items, path)


class PortfolioAnnotator:
    """Uniformly annotate all unlabeled contexts D_U with every deduplicated teacher in E."""

    def __init__(
        self,
        backend: LLMBackend,
        task: TaskAdapter,
        config: Stage1Config,
    ) -> None:
        self.backend = backend
        self.task = task
        self.config = config

    def annotate(
        self,
        programs: Sequence[DecisionProgram],
        unlabeled_examples: Sequence[DecisionExample],
        demo_pool: Sequence[DecisionExample],
        output_dir: str | Path,
        dev_examples: Sequence[DecisionExample] | None = None,
        dev_predictions: dict[str, dict[str, int | None]] | None = None,
        resume: bool = True,
    ) -> AnnotationBundle:
        """Annotate D_U with every unique teacher, writing hard stream + vote/soft bundles."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        # Enforce strict hash deduplication before annotation
        dedup_programs: list[DecisionProgram] = []
        seen_hashes: set[str] = set()
        for prog in programs:
            h = prog.normalized_hash()
            if h not in seen_hashes:
                seen_hashes.add(h)
                dedup_programs.append(prog)

        teacher_hashes = [p.normalized_hash() for p in dedup_programs]
        raw_cache_path = out / "raw_annotations.jsonl"

        # Resume support: load any previously completed (teacher_hash, example_id) calls
        completed: dict[tuple[str, str], TeacherAnnotation] = {}
        if resume and raw_cache_path.exists():
            for row in load_jsonl(raw_cache_path):
                ann = TeacherAnnotation.model_validate(row)
                completed[(ann.teacher_hash, ann.example_id)] = ann

        # Build list of pending calls
        pending: list[tuple[DecisionProgram, str, DecisionExample]] = []
        for prog, th in zip(dedup_programs, teacher_hashes):
            for ex in unlabeled_examples:
                if (th, ex.example_id) not in completed:
                    pending.append((prog, th, ex))

        def _annotate_one(
            item: tuple[DecisionProgram, str, DecisionExample],
        ) -> TeacherAnnotation:
            prog, th, ex = item
            msgs = prog.render_messages(ex, self.task, demo_pool=demo_pool)
            resp = self.backend.complete(
                msgs,
                temperature=self.config.llm.eval_temperature,
                enable_truncation_retry=True,
            )
            choice = self.task.parse_choice(resp.text, ex.num_candidates)
            return TeacherAnnotation(
                example_id=ex.example_id,
                teacher_hash=th,
                predicted_choice=choice,
                raw_output=resp.text[:512],
                retried_extended=resp.retried_extended,
                truncated=(resp.finish_reason == "length"),
                parse_error=(choice is None),
            )

        if pending:
            max_workers = max(1, self.config.llm.max_concurrency)
            with raw_cache_path.open("a", encoding="utf-8") as cache_f:
                if max_workers == 1:
                    for item in pending:
                        ann = _annotate_one(item)
                        completed[(ann.teacher_hash, ann.example_id)] = ann
                        cache_f.write(ann.model_dump_json() + "\n")
                else:
                    with ThreadPoolExecutor(max_workers=max_workers) as pool:
                        futures = [pool.submit(_annotate_one, item) for item in pending]
                        for fut in as_completed(futures):
                            ann = fut.result()
                            completed[(ann.teacher_hash, ann.example_id)] = ann
                            cache_f.write(ann.model_dump_json() + "\n")

        # Fit optional dev-calibrated teacher weights for ablation
        calib_weights: list[float] | None = None
        if (
            self.config.calibrate_dev_soft_targets
            and dev_examples is not None
            and dev_predictions is not None
        ):
            calib_weights = fit_dev_calibrated_weights(
                dev_examples=dev_examples,
                dev_predictions=dev_predictions,
                teacher_hashes=teacher_hashes,
                l2_reg=self.config.calibration_l2_reg,
            )

        # Build hard stream D_U^hard and per-context UnlabeledSupervision
        hard_rows: list[HardPseudoLabel] = []
        supervision_rows: list[UnlabeledSupervision] = []
        num_retried = 0
        num_parse_errors = 0

        for ex in unlabeled_examples:
            c = ex.num_candidates
            votes = [0] * c
            calib_scores = [0.0] * c if calib_weights is not None else None

            for idx, th in enumerate(teacher_hashes):
                ann = completed.get((th, ex.example_id))
                if ann is None:
                    continue
                if ann.retried_extended:
                    num_retried += 1
                if ann.predicted_choice is None or not (0 <= ann.predicted_choice < c):
                    num_parse_errors += 1
                    continue

                votes[ann.predicted_choice] += 1
                if calib_scores is not None and calib_weights is not None:
                    calib_scores[ann.predicted_choice] += calib_weights[idx]

                hard_rows.append(
                    HardPseudoLabel(
                        example_id=ex.example_id,
                        teacher_hash=th,
                        pseudo_label=ann.predicted_choice,
                        domain=ex.domain,
                    )
                )

            smoothed = compute_laplace_smoothed_votes(votes, alpha=self.config.laplace_alpha)
            calibrated_soft: list[float] | None = None
            if calib_scores is not None:
                total_w = sum(calib_scores)
                if total_w > 0:
                    calibrated_soft = [s / total_w for s in calib_scores]
                else:
                    calibrated_soft = [1.0 / c] * c

            supervision_rows.append(
                UnlabeledSupervision(
                    example_id=ex.example_id,
                    num_candidates=c,
                    vote_counts=votes,
                    smoothed_votes=smoothed,
                    calibrated_soft=calibrated_soft,
                )
            )

        hard_stream_path = out / "hard_stream.jsonl"
        supervision_path = out / "unlabeled_supervision.jsonl"
        save_jsonl(hard_rows, hard_stream_path)
        save_jsonl(supervision_rows, supervision_path)

        bundle = AnnotationBundle(
            num_teachers=len(dedup_programs),
            num_unlabeled=len(unlabeled_examples),
            num_hard_rows=len(hard_rows),
            num_retried_extended=num_retried,
            num_parse_errors=num_parse_errors,
            teacher_hashes=teacher_hashes,
            calibrated_weights=calib_weights,
            hard_stream_path=str(hard_stream_path),
            supervision_path=str(supervision_path),
        )
        bundle.save_manifest(out)
        return bundle
