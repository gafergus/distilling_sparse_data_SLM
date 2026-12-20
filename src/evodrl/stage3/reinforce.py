"""Stage 3 (Reinforce): Teacher-anchored few-shot RL trainer.

Implements Equation (2):
    L_Stage3(theta) = L_RL(theta; D_L^rl)
                      + beta_ref * D_KL(pi_theta || pi_KD)
                      + lambda   * E_{x ~ D_U}[ D_KL(q_{D_U}(. | x) || pi_theta(. | x)) ]

Supports all three Stage 3 optimization algorithms from the paper:
  1. exact_pg: Analytical C-choice policy gradient + exact reference KL (zero sampling variance).
  2. grpo:     Group Relative Policy Optimization (n rollouts, clipped surrogate, group advantages).
  3. gold_ce:  Continued gold cross-entropy ablation (with optional D_U KL anchor).
"""

from __future__ import annotations

import contextlib
import copy
import math
import random
import warnings
from collections.abc import Sequence
from pathlib import Path

import torch
import torch.nn.functional as F
from pydantic import BaseModel

from evodrl.core.config import Stage3Config
from evodrl.core.formatting import AnswerOnlyFormatter
from evodrl.core.schema import (
    DecisionExample,
    UnlabeledSupervision,
    permute_distribution,
)
from evodrl.core.tasks import RewardFn, TaskAdapter, default_binary_reward
from evodrl.stage2.student import ChoiceStudentModel


class Stage3Result(BaseModel):
    """Training summary and diagnostics for a Stage 3 RL run."""

    algorithm: str
    anchor_type: str
    seed: int
    steps_completed: int
    first_step_reward: float
    final_step_reward: float
    mean_advantage_std: float
    gold_memorization_warning: bool
    checkpoint_dir: str
    reward_history: list[float]
    anchor_kl_history: list[float]


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _compute_step_budget(num_rl_gold: int, config: Stage3Config) -> int:
    """Compute exact step budget: floor(N_rl * num_passes / prompt_batch_size).

    Matches paper defaults:
      - Split-Gold (400 rows, 3 passes, batch 64) -> 18 steps
      - Pure-Pseudo (800 rows, 3 passes, batch 64) -> 37 steps
    """
    if config.max_steps is not None:
        return max(1, int(config.max_steps))
    total_prompts = num_rl_gold * config.num_passes
    return max(1, total_prompts // config.prompt_batch_size)


class _EMAWrapper:
    """Optional exponential moving average of student parameters (Appendix B ablation)."""

    def __init__(self, model: torch.nn.Module, decay: float) -> None:
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for k, v in model.state_dict().items():
            if v.is_floating_point():
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)
            else:
                self.shadow[k].copy_(v.detach())

    def apply_to(self, model: torch.nn.Module) -> None:
        model.load_state_dict(self.shadow, strict=True)


class Stage3Reinforcer:
    """Teacher-anchored few-shot RL trainer initialized strictly from a Stage 2 checkpoint."""

    def __init__(
        self,
        student: ChoiceStudentModel,
        task: TaskAdapter,
        config: Stage3Config,
        system_prompt: str | None = None,
        reward_fn: RewardFn | None = None,
        max_seq_len: int = 2048,
    ) -> None:
        self.student = student
        self.task = task
        self.config = config
        self.reward_fn: RewardFn = reward_fn or default_binary_reward
        self.formatter = AnswerOnlyFormatter(
            task=task,
            tokenizer=student.tokenizer,
            system_prompt=system_prompt,
            max_seq_len=max_seq_len,
        )
        # Frozen reference policy pi_KD
        self.ref_student = copy.deepcopy(student)
        self.ref_student.eval()
        for p in self.ref_student.parameters():
            p.requires_grad_(False)

    def _build_rl_schedule(
        self, rl_gold: Sequence[DecisionExample], num_steps: int, rng: random.Random
    ) -> list[DecisionExample]:
        """Build multi-pass schedule over D_L^rl with fresh candidate permutations each pass."""
        needed = num_steps * self.config.prompt_batch_size
        schedule: list[DecisionExample] = []
        while len(schedule) < needed:
            pass_copy = list(rl_gold)
            rng.shuffle(pass_copy)
            for ex in pass_copy:
                if self.config.permute_candidates:
                    ex_perm, _ = ex.permute_candidates(rng=rng)
                    schedule.append(ex_perm)
                else:
                    schedule.append(ex)
                if len(schedule) >= needed:
                    break
        return schedule

    def _sample_unlabeled_batch(
        self,
        unlabeled_examples: Sequence[DecisionExample],
        supervision_map: dict[str, UnlabeledSupervision],
        batch_size: int,
        rng: random.Random,
    ) -> tuple[list, list[list[float]]]:
        chosen = [rng.choice(unlabeled_examples) for _ in range(batch_size)]
        encoded = []
        targets = []
        for ex in chosen:
            sup = supervision_map[ex.example_id]
            dist = sup.get_target_distribution(self.config.anchor_type)
            if self.config.permute_candidates:
                ex_perm, perm = ex.permute_candidates(rng=rng)
                dist = permute_distribution(dist, perm)
                encoded.append(self.formatter.encode(ex_perm))
            else:
                encoded.append(self.formatter.encode(ex))
            targets.append(dist)
        return encoded, targets

    def _reward_tensor(self, batch: Sequence[DecisionExample]) -> torch.Tensor:
        rows = [
            [float(self.reward_fn(ex, c)) for c in range(ex.num_candidates)]
            for ex in batch
        ]
        return torch.tensor(rows, dtype=torch.float32, device=self.student.device)

    def _step_exact_pg(
        self,
        rl_batch: Sequence[DecisionExample],
    ) -> tuple[torch.Tensor, float, float]:
        """Exact C-choice policy gradient + analytical reference KL (zero sampling variance)."""
        encoded = [self.formatter.encode(ex) for ex in rl_batch]
        logits, aux = self.student.get_choice_logits(encoded)
        log_pi = F.log_softmax(logits, dim=-1)
        pi = log_pi.exp()

        with torch.no_grad():
            ref_logits, _ = self.ref_student.get_choice_logits(encoded)
            log_ref = F.log_softmax(ref_logits, dim=-1)

        rewards = self._reward_tensor(rl_batch)  # (B, C)
        expected_reward = (pi * rewards).sum(dim=-1)  # (B,)

        if self.config.exact_pg_normalize_adv:
            with torch.no_grad():
                mean_r = expected_reward.unsqueeze(-1)
                var_r = (pi * (rewards - mean_r) ** 2).sum(dim=-1, keepdim=True)
                adv = (rewards - mean_r) / torch.sqrt(var_r + 1e-8)
            pg_loss = -(pi * adv).sum(dim=-1).mean()
        else:
            # Unnormalized analytical policy gradient: minimize -E_{a ~ pi}[r(x, a)]
            pg_loss = -expected_reward.mean()

        # Exact analytical reference KL: D_KL(pi_theta || pi_KD)
        ref_kl = (pi * (log_pi - log_ref)).sum(dim=-1).mean()
        total = pg_loss + self.config.ref_kl_weight * ref_kl
        if "mi_loss" in aux:
            total = total + 0.1 * aux["mi_loss"]

        with torch.no_grad():
            mean_r_val = float(expected_reward.mean().item())
            adv_std = float(
                torch.sqrt((pi * (rewards - expected_reward.unsqueeze(-1)) ** 2).sum(dim=-1)).mean().item()
            )
        return total, mean_r_val, adv_std

    def _step_grpo(
        self,
        rl_batch: Sequence[DecisionExample],
        rng_gen: torch.Generator,
    ) -> tuple[torch.Tensor, float, float]:
        """GRPO with n rollouts per prompt, within-group normalized advantages, and ref KL."""
        encoded = [self.formatter.encode(ex) for ex in rl_batch]
        rewards_table = self._reward_tensor(rl_batch)  # (B, C)
        n_rollouts = self.config.grpo_num_rollouts

        # Sample n rollouts from old policy (detached current policy)
        with torch.no_grad():
            old_logits, _ = self.student.get_choice_logits(encoded)
            old_log_pi = F.log_softmax(old_logits, dim=-1)
            old_pi = old_log_pi.exp()
            # Sample (B, n_rollouts) actions on CPU generator for determinism across devices
            actions = torch.multinomial(
                old_pi.cpu(), num_samples=n_rollouts, replacement=True, generator=rng_gen
            ).to(self.student.device)
            sampled_old_logp = torch.gather(old_log_pi, dim=-1, index=actions)  # (B, n)
            sampled_rewards = torch.gather(rewards_table, dim=-1, index=actions)  # (B, n)

            group_mean = sampled_rewards.mean(dim=-1, keepdim=True)
            group_std = sampled_rewards.std(dim=-1, unbiased=False, keepdim=True)
            advantages = torch.where(
                group_std > 1e-6,
                (sampled_rewards - group_mean) / (group_std + 1e-8),
                torch.zeros_like(sampled_rewards),
            )

            ref_logits, _ = self.ref_student.get_choice_logits(encoded)
            log_ref = F.log_softmax(ref_logits, dim=-1)

        # Evaluate current policy
        logits, aux = self.student.get_choice_logits(encoded)
        log_pi = F.log_softmax(logits, dim=-1)
        pi = log_pi.exp()
        sampled_logp = torch.gather(log_pi, dim=-1, index=actions)  # (B, n)

        ratio = torch.exp(sampled_logp - sampled_old_logp)
        eps = self.config.grpo_clip_eps
        clipped_ratio = torch.clamp(ratio, 1.0 - eps, 1.0 + eps)
        surrogate = torch.minimum(ratio * advantages, clipped_ratio * advantages)
        grpo_loss = -surrogate.mean()

        ref_kl = (pi * (log_pi - log_ref)).sum(dim=-1).mean()
        total = grpo_loss + self.config.ref_kl_weight * ref_kl
        if "mi_loss" in aux:
            total = total + 0.1 * aux["mi_loss"]

        mean_r_val = float(sampled_rewards.mean().item())
        adv_std = float(group_std.mean().item())
        return total, mean_r_val, adv_std

    def _step_gold_ce(
        self,
        rl_batch: Sequence[DecisionExample],
    ) -> tuple[torch.Tensor, float, float]:
        """Continued Gold CE baseline/control (optional D_U KL added outside)."""
        encoded = [self.formatter.encode(ex) for ex in rl_batch]
        targets = [int(ex.label) for ex in rl_batch]  # type: ignore[arg-type]
        ce_loss, _ = self.student.compute_answer_only_sft_loss(encoded, targets)
        with torch.no_grad():
            logits, _ = self.student.get_choice_logits(encoded)
            preds = logits.argmax(dim=-1).cpu().tolist()
            hits = [1.0 if p == t else 0.0 for p, t in zip(preds, targets)]
            acc = sum(hits) / max(1, len(hits))
        return ce_loss, acc, 0.0

    def train(
        self,
        rl_gold: Sequence[DecisionExample],
        unlabeled_examples: Sequence[DecisionExample],
        supervision_map: dict[str, UnlabeledSupervision],
        output_dir: str | Path,
        seed: int = 0,
    ) -> Stage3Result:
        """Run Stage 3 teacher-anchored few-shot RL and save the final checkpoint."""
        if not rl_gold:
            raise ValueError("Stage 3 requires non-empty held-out rl_gold")

        _set_seed(seed)
        rng = random.Random(seed)
        rng_gen = torch.Generator().manual_seed(seed)
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        valid_u = [ex for ex in unlabeled_examples if ex.example_id in supervision_map]
        if self.config.anchor_kl_weight > 0.0 and not valid_u:
            raise ValueError(
                "anchor_kl_weight > 0 requires unlabeled_examples with matching supervision_map"
            )

        num_steps = _compute_step_budget(len(rl_gold), self.config)
        schedule = self._build_rl_schedule(rl_gold, num_steps, rng)

        optimizer = torch.optim.AdamW(
            self.student.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        ema = (
            _EMAWrapper(self.student, self.config.ema_decay)
            if self.config.ema_decay is not None
            else None
        )
        use_amp = self.config.bf16 and self.student.device.type == "cuda"

        self.student.train()
        reward_history: list[float] = []
        anchor_kl_history: list[float] = []
        adv_stds: list[float] = []
        gold_mem_warn = False

        mini_bs = min(self.config.mini_batch_size, self.config.prompt_batch_size)
        num_accum = max(1, math.ceil(self.config.prompt_batch_size / mini_bs))
        u_per_accum = max(1, math.ceil(self.config.unlabeled_batch_size / num_accum))

        for step in range(num_steps):
            step_prompts = schedule[
                step * self.config.prompt_batch_size : (step + 1) * self.config.prompt_batch_size
            ]
            optimizer.zero_grad(set_to_none=True)

            step_rewards: list[float] = []
            step_adv_stds: list[float] = []
            step_anchor_kls: list[float] = []

            for m_idx in range(num_accum):
                sub_rl = step_prompts[m_idx * mini_bs : (m_idx + 1) * mini_bs]
                if not sub_rl:
                    continue

                amp_ctx = (
                    torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                    if use_amp
                    else contextlib.nullcontext()
                )
                with amp_ctx:
                    if self.config.algorithm == "exact_pg":
                        rl_loss, r_val, a_std = self._step_exact_pg(sub_rl)
                    elif self.config.algorithm == "grpo":
                        rl_loss, r_val, a_std = self._step_grpo(sub_rl, rng_gen)
                    elif self.config.algorithm == "gold_ce":
                        rl_loss, r_val, a_std = self._step_gold_ce(sub_rl)
                    else:
                        raise ValueError(f"Unknown Stage 3 algorithm: {self.config.algorithm}")

                    total_loss = rl_loss
                    anchor_val = 0.0
                    if self.config.anchor_kl_weight > 0.0 and valid_u:
                        u_enc, u_dists = self._sample_unlabeled_batch(
                            valid_u, supervision_map, u_per_accum, rng
                        )
                        anchor_kl = self.student.compute_soft_kl_loss(u_enc, u_dists)
                        total_loss = total_loss + self.config.anchor_kl_weight * anchor_kl
                        anchor_val = float(anchor_kl.detach().cpu().item())

                    scaled_loss = total_loss / float(num_accum)

                scaled_loss.backward()
                step_rewards.append(r_val)
                step_adv_stds.append(a_std)
                step_anchor_kls.append(anchor_val)

            torch.nn.utils.clip_grad_norm_(self.student.parameters(), self.config.max_grad_norm)
            optimizer.step()
            if ema is not None:
                ema.update(self.student)

            mean_r = sum(step_rewards) / max(1, len(step_rewards))
            mean_adv = sum(step_adv_stds) / max(1, len(step_adv_stds))
            mean_kl = sum(step_anchor_kls) / max(1, len(step_anchor_kls))
            reward_history.append(mean_r)
            adv_stds.append(mean_adv)
            anchor_kl_history.append(mean_kl)

            if step == 0 and mean_r >= self.config.gold_memorization_warn_threshold:
                gold_mem_warn = True
                warnings.warn(
                    f"Gold-Memorization Trap detected! Step-1 RL reward is {mean_r:.3f} "
                    f"(>= {self.config.gold_memorization_warn_threshold:.2f}). "
                    "Ensure Stage 3 RL gold D_L^rl was strictly isolated from Stage 2 SFT.",
                    RuntimeWarning,
                    stacklevel=2,
                )

            if self.config.save_every_steps > 0 and (step + 1) % self.config.save_every_steps == 0:
                self.student.save_pretrained(out / f"step_{step + 1}")

        if ema is not None:
            ema.apply_to(self.student)

        ckpt_dir = self.student.save_pretrained(out / "final")
        return Stage3Result(
            algorithm=self.config.algorithm,
            anchor_type=self.config.anchor_type,
            seed=seed,
            steps_completed=num_steps,
            first_step_reward=reward_history[0] if reward_history else 0.0,
            final_step_reward=reward_history[-1] if reward_history else 0.0,
            mean_advantage_std=sum(adv_stds) / max(1, len(adv_stds)),
            gold_memorization_warning=gold_mem_warn,
            checkpoint_dir=str(ckpt_dir),
            reward_history=reward_history,
            anchor_kl_history=anchor_kl_history,
        )
