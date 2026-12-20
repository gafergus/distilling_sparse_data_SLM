"""Stage 2 (Distill): Hard-stream multi-teacher distillation with gold isolation.

Implements all Stage 2 training regimes from Section 4.2 & Section 5:
  - pure_pseudo: 16 pseudo rows/step, 0 gold rows (reserves all D_L^fit for Stage 3)
  - split_gold:  4 gold + 12 pseudo rows/step with equal stream weighting, using
                 entity-disjoint D_L^sft while holding D_L^rl strictly unseen
  - all_gold:    4 gold + 12 pseudo rows/step using all D_L^fit (ablation)
  - gold_only:   gold SFT baseline (no pseudo-labels)
  - soft_kd:     forward KL distillation on q_calib or q_vote (ablation)
"""

from __future__ import annotations

import contextlib
import math
import random
from collections.abc import Sequence
from pathlib import Path

import torch
from pydantic import BaseModel

from evodrl.core.config import Stage2Config
from evodrl.core.formatting import AnswerOnlyFormatter
from evodrl.core.schema import (
    DecisionExample,
    HardPseudoLabel,
    UnlabeledSupervision,
    permute_distribution,
)
from evodrl.core.tasks import TaskAdapter
from evodrl.stage2.student import ChoiceStudentModel


class Stage2Result(BaseModel):
    """Training summary and saved checkpoint path for a Stage 2 run."""

    mode: str
    seed: int
    steps_completed: int
    final_loss: float
    checkpoint_dir: str
    loss_history: list[float]


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / max(1, warmup_steps)
    progress = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


class _InfiniteStream:
    """Epoch-shuffling infinite batch sampler."""

    def __init__(self, items: Sequence, seed: int) -> None:
        self._items = list(items)
        self._rng = random.Random(seed)
        self._buf: list = []
        self._pos = 0
        self._refill()

    def _refill(self) -> None:
        self._buf = list(self._items)
        self._rng.shuffle(self._buf)
        self._pos = 0

    def next_batch(self, batch_size: int) -> list:
        out = []
        while len(out) < batch_size:
            if self._pos >= len(self._buf):
                self._refill()
            need = batch_size - len(out)
            take = self._buf[self._pos : self._pos + need]
            self._pos += len(take)
            out.extend(take)
        return out


class Stage2Distiller:
    """Trainer for Stage 2 hard-stream multi-teacher distillation."""

    def __init__(
        self,
        student: ChoiceStudentModel,
        task: TaskAdapter,
        config: Stage2Config,
        system_prompt: str | None = None,
    ) -> None:
        self.student = student
        self.task = task
        self.config = config
        self.formatter = AnswerOnlyFormatter(
            task=task,
            tokenizer=student.tokenizer,
            system_prompt=system_prompt,
            max_seq_len=config.max_seq_len,
        )

    def _encode_batch(
        self,
        examples: Sequence[DecisionExample],
        labels: Sequence[int],
        rng: random.Random,
    ) -> tuple[list, list[int]]:
        encoded_list = []
        target_list = []
        for ex, lbl in zip(examples, labels):
            ex_with_lbl = ex.model_copy(update={"label": lbl})
            if self.config.permute_candidates:
                ex_with_lbl, _ = ex_with_lbl.permute_candidates(rng=rng)
            encoded_list.append(self.formatter.encode(ex_with_lbl))
            target_list.append(int(ex_with_lbl.label))  # type: ignore[arg-type]
        return encoded_list, target_list

    def _encode_soft_batch(
        self,
        examples: Sequence[DecisionExample],
        supervision_map: dict[str, UnlabeledSupervision],
        rng: random.Random,
    ) -> tuple[list, list[list[float]]]:
        encoded_list = []
        target_dists = []
        for ex in examples:
            sup = supervision_map[ex.example_id]
            dist = sup.get_target_distribution(self.config.soft_kd_anchor)
            if self.config.permute_candidates:
                ex_perm, perm = ex.permute_candidates(rng=rng)
                dist = permute_distribution(dist, perm)
                encoded_list.append(self.formatter.encode(ex_perm))
            else:
                encoded_list.append(self.formatter.encode(ex))
            target_dists.append(dist)
        return encoded_list, target_dists

    def train(
        self,
        output_dir: str | Path,
        seed: int = 0,
        sft_gold: Sequence[DecisionExample] | None = None,
        unlabeled_examples: Sequence[DecisionExample] | None = None,
        hard_stream: Sequence[HardPseudoLabel] | None = None,
        supervision_map: dict[str, UnlabeledSupervision] | None = None,
    ) -> Stage2Result:
        """Run Stage 2 distillation and save the resulting student checkpoint."""
        _set_seed(seed)
        rng = random.Random(seed)
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        mode = self.config.mode
        unlabeled_by_id = {ex.example_id: ex for ex in (unlabeled_examples or [])}

        # Validate required streams per mode
        gold_stream: _InfiniteStream | None = None
        pseudo_stream: _InfiniteStream | None = None
        soft_stream: _InfiniteStream | None = None

        if mode in ("split_gold", "all_gold", "gold_only"):
            if not sft_gold:
                raise ValueError(f"Stage 2 mode '{mode}' requires non-empty sft_gold")
            gold_stream = _InfiniteStream(sft_gold, seed=seed + 101)

        if mode in ("pure_pseudo", "split_gold", "all_gold"):
            if not hard_stream:
                raise ValueError(f"Stage 2 mode '{mode}' requires non-empty hard_stream")
            valid_rows = [r for r in hard_stream if r.example_id in unlabeled_by_id]
            if not valid_rows:
                raise ValueError("No hard_stream rows matched unlabeled_examples IDs")
            pseudo_stream = _InfiniteStream(valid_rows, seed=seed + 202)

        if mode == "soft_kd":
            if not unlabeled_examples or not supervision_map:
                raise ValueError("Stage 2 mode 'soft_kd' requires unlabeled_examples and supervision_map")
            valid_u = [ex for ex in unlabeled_examples if ex.example_id in supervision_map]
            soft_stream = _InfiniteStream(valid_u, seed=seed + 303)

        optimizer = torch.optim.AdamW(
            self.student.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        warmup_steps = round(self.config.steps * self.config.warmup_ratio)
        use_amp = self.config.bf16 and self.student.device.type == "cuda"

        self.student.train()
        loss_history: list[float] = []

        for step in range(self.config.steps):
            lr = _cosine_lr(step, self.config.steps, self.config.learning_rate, warmup_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            amp_ctx = (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if use_amp
                else contextlib.nullcontext()
            )

            with amp_ctx:
                if mode == "pure_pseudo":
                    assert pseudo_stream is not None
                    rows = pseudo_stream.next_batch(self.config.batch_size)
                    exs = [unlabeled_by_id[r.example_id] for r in rows]
                    lbls = [r.pseudo_label for r in rows]
                    enc, tgts = self._encode_batch(exs, lbls, rng)
                    loss, aux = self.student.compute_answer_only_sft_loss(enc, tgts)
                    if "mi_loss" in aux:
                        loss = loss + self.config.mi_reg_weight * aux["mi_loss"]

                elif mode == "gold_only":
                    assert gold_stream is not None
                    g_exs = gold_stream.next_batch(self.config.batch_size)
                    g_lbls = [int(ex.label) for ex in g_exs]
                    enc, tgts = self._encode_batch(g_exs, g_lbls, rng)
                    loss, aux = self.student.compute_answer_only_sft_loss(enc, tgts)
                    if "mi_loss" in aux:
                        loss = loss + self.config.mi_reg_weight * aux["mi_loss"]

                elif mode in ("split_gold", "all_gold"):
                    assert gold_stream is not None and pseudo_stream is not None
                    g_exs = gold_stream.next_batch(self.config.gold_rows_per_step)
                    g_lbls = [int(ex.label) for ex in g_exs]
                    g_enc, g_tgts = self._encode_batch(g_exs, g_lbls, rng)
                    g_loss, g_aux = self.student.compute_answer_only_sft_loss(g_enc, g_tgts)

                    p_rows = pseudo_stream.next_batch(self.config.pseudo_rows_per_step)
                    p_exs = [unlabeled_by_id[r.example_id] for r in p_rows]
                    p_lbls = [r.pseudo_label for r in p_rows]
                    p_enc, p_tgts = self._encode_batch(p_exs, p_lbls, rng)
                    p_loss, p_aux = self.student.compute_answer_only_sft_loss(p_enc, p_tgts)

                    # Paper Section 5: 4 gold + 12 pseudo-label rows/step with equal stream weighting
                    loss = 0.5 * g_loss + 0.5 * p_loss
                    if "mi_loss" in p_aux:
                        loss = loss + self.config.mi_reg_weight * (
                            0.5 * g_aux["mi_loss"] + 0.5 * p_aux["mi_loss"]
                        )

                elif mode == "soft_kd":
                    assert soft_stream is not None and supervision_map is not None
                    u_exs = soft_stream.next_batch(self.config.batch_size)
                    enc, dists = self._encode_soft_batch(u_exs, supervision_map, rng)
                    loss = self.student.compute_soft_kl_loss(enc, dists)

                else:
                    raise ValueError(f"Unsupported Stage 2 mode: {mode}")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.student.parameters(), self.config.max_grad_norm)
            optimizer.step()
            loss_history.append(float(loss.detach().cpu().item()))

            if self.config.save_every_steps > 0 and (step + 1) % self.config.save_every_steps == 0:
                self.student.save_pretrained(out / f"step_{step + 1}")

        ckpt_dir = self.student.save_pretrained(out / "final")
        return Stage2Result(
            mode=mode,
            seed=seed,
            steps_completed=self.config.steps,
            final_loss=loss_history[-1] if loss_history else 0.0,
            checkpoint_dir=str(ckpt_dir),
            loss_history=loss_history,
        )
