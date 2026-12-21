"""Tinker managed-GPU distillation backend (Thinking Machines Lab).

Implements both Tinker Cookbook distillation recipes adapted for EvoDRL:
  1. Off-Policy / Hard-Stream Distillation (Stage 2 SFT & Soft-KL on Tinker):
     Trains a LoRA student via `TrainingClient.forward_backward(..., loss_fn="cross_entropy")`
     using exact answer-only `Datum` masks ([choice_tok, eos_tok]) and Gold Isolation.
  2. On-Policy Distillation (OPD) & Stage 3 Teacher-Anchored RL on Tinker:
     - OPD: Samples on-policy student rollouts via `SamplingClient`, scores them with a
       frozen Tinker teacher via `compute_logprobs`, forms reverse-KL token advantages
       `A = log p_teacher - log p_student`, and updates via `loss_fn="importance_sampling"`.
     - Stage 3 Vote-Anchored RL: Combines `importance_sampling` RL updates on held-out gold
       D_L^rl with forward-KL anchor datums on D_U weighted by `lambda * q_vote(c | x)`.

Reference: https://tinker-docs.thinkingmachines.ai/cookbook/recipes/distillation/
"""

from __future__ import annotations

import math
import os
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel

from evodrl.core.config import Stage2Config, Stage3Config, TinkerConfig
from evodrl.core.formatting import AnswerOnlyFormatter
from evodrl.core.schema import (
    DecisionExample,
    HardPseudoLabel,
    UnlabeledSupervision,
    permute_distribution,
)
from evodrl.core.tasks import RewardFn, TaskAdapter, default_binary_reward
from evodrl.stage2.student import SimpleCharTokenizer


class TinkerDistillResult(BaseModel):
    """Summary of a Tinker off-policy, on-policy, or Stage 3 RL distillation run."""

    mode: str
    base_model: str
    teacher_model: str | None = None
    lora_rank: int
    steps_completed: int
    final_metric: float
    checkpoint_uri: str
    metric_history: list[float]


# ---------------------------------------------------------------------------
# Lightweight offline mock of the Tinker SDK for unit tests & dry runs
# ---------------------------------------------------------------------------


@dataclass
class _MockFuture:
    _value: Any

    def result(self) -> Any:
        return self._value


@dataclass
class _MockModelInput:
    tokens: list[int]

    @classmethod
    def from_ints(cls, tokens: Sequence[int]) -> _MockModelInput:
        return cls(tokens=[int(t) for t in tokens])


@dataclass
class _MockDatum:
    model_input: Any
    loss_fn_inputs: dict[str, Any]


@dataclass
class _MockAdamParams:
    learning_rate: float = 1e-4
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8


@dataclass
class _MockForwardBackwardResult:
    loss_fn_outputs: list[dict[str, Any]] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)


class _MockSamplingClient:
    """Offline mock of `tinker.SamplingClient` for deterministic tests."""

    def __init__(self, model_name: str, bias: float = 0.0) -> None:
        self.model_name = model_name
        self.bias = bias

    def compute_logprobs(self, model_input: Any) -> _MockFuture:
        tokens = getattr(model_input, "tokens", [])
        # Deterministic pseudo-logprobs in [-2.5, -0.1]
        out: list[float | None] = [None]
        for t in tokens[1:]:
            val = -0.2 - ((int(t) * 17 + int(abs(self.bias) * 100)) % 20) * 0.1
            out.append(val)
        return _MockFuture(out)


class _MockTrainingClient:
    """Offline mock of `tinker.TrainingClient` implementing Tinker's future-based API."""

    def __init__(self, base_model: str, rank: int = 32) -> None:
        self.base_model = base_model
        self.rank = rank
        self._tokenizer = SimpleCharTokenizer()
        self.forward_backward_calls: list[tuple[str, int]] = []
        self.optim_steps: int = 0

    def get_tokenizer(self) -> SimpleCharTokenizer:
        return self._tokenizer

    def forward_backward(self, data: Sequence[Any], loss_fn: str = "cross_entropy") -> _MockFuture:
        self.forward_backward_calls.append((loss_fn, len(data)))
        loss = max(0.05, 1.5 * math.exp(-0.15 * self.optim_steps))
        return _MockFuture(_MockForwardBackwardResult(metrics={"loss:sum": loss * max(1, len(data)), "loss": loss}))

    def optim_step(self, adam_params: Any) -> _MockFuture:
        self.optim_steps += 1
        return _MockFuture({"step": self.optim_steps, "lr": getattr(adam_params, "learning_rate", 0.0)})

    def save_weights_and_get_sampling_client(self, name: str = "step") -> _MockSamplingClient:
        return _MockSamplingClient(f"tinker://mock/{self.base_model}/{name}", bias=0.1 * self.optim_steps)

    def save_state(self, name: str = "final") -> _MockFuture:
        return _MockFuture({"path": f"tinker://mock/{self.base_model}/weights/{name}"})


class MockTinkerServiceClient:
    """Offline drop-in replacement for `tinker.ServiceClient` used in tests and dry runs."""

    def __init__(self) -> None:
        self.created_training_clients: list[_MockTrainingClient] = []
        self.created_sampling_clients: list[_MockSamplingClient] = []

    def create_lora_training_client(
        self, base_model: str, rank: int = 32, **kwargs: Any
    ) -> _MockTrainingClient:
        client = _MockTrainingClient(base_model=base_model, rank=rank)
        self.created_training_clients.append(client)
        return client

    def create_sampling_client(
        self, base_model: str | None = None, model_path: str | None = None, **kwargs: Any
    ) -> _MockSamplingClient:
        name = model_path or base_model or "mock-teacher"
        client = _MockSamplingClient(model_name=name, bias=0.5)
        self.created_sampling_clients.append(client)
        return client


# ---------------------------------------------------------------------------
# Real vs Mock Tinker SDK helpers
# ---------------------------------------------------------------------------


def _import_tinker_types(use_mock: bool = False) -> tuple[Any, Any, Any]:
    """Return `(ModelInput, Datum, AdamParams)` from `tinker.types` or offline mocks."""
    if use_mock:
        return _MockModelInput, _MockDatum, _MockAdamParams
    try:
        from tinker import types as tinker_types
    except ImportError as exc:
        raise ImportError(
            "tinker package is required for Tinker distillation. "
            "Install with: pip install 'distilling-sparse-data-slm[tinker]' (or `pip install tinker`) "
            "and set TINKER_API_KEY."
        ) from exc
    return tinker_types.ModelInput, tinker_types.Datum, tinker_types.AdamParams


def create_tinker_service_client(config: TinkerConfig) -> Any:
    """Create a real `tinker.ServiceClient` or `MockTinkerServiceClient` if `use_mock=True`."""
    if config.use_mock:
        return MockTinkerServiceClient()
    try:
        import tinker
    except ImportError as exc:
        raise ImportError(
            "tinker package is required for Tinker distillation. "
            "Install with: pip install 'distilling-sparse-data-slm[tinker]' (or `pip install tinker`)."
        ) from exc
    if config.api_key_env and config.api_key_env not in os.environ:
        raise RuntimeError(
            f"Environment variable '{config.api_key_env}' is not set. "
            "Export your Tinker API key or set `tinker.use_mock: true` for offline dry runs."
        )
    return tinker.ServiceClient()


def build_answer_only_sft_datum(
    prompt_ids: Sequence[int],
    choice_token_id: int,
    eos_token_id: int,
    token_weight: float = 1.0,
    model_input_cls: Any = _MockModelInput,
    datum_cls: Any = _MockDatum,
) -> Any:
    """Build a Tinker `Datum` supervising strictly `[choice_token_id, eos_token_id]`."""
    completion = [int(choice_token_id), int(eos_token_id)]
    full_seq = [int(t) for t in prompt_ids] + completion
    prompt_mask = [0.0] * (len(prompt_ids) - 1)
    weights = prompt_mask + [float(token_weight), float(token_weight)]
    return datum_cls(
        model_input=model_input_cls.from_ints(full_seq[:-1]),
        loss_fn_inputs={
            "target_tokens": full_seq[1:],
            "weights": weights,
        },
    )


def build_soft_kl_datums(
    prompt_ids: Sequence[int],
    choice_token_ids: Sequence[int],
    eos_token_id: int,
    target_probs: Sequence[float],
    scale: float = 1.0,
    model_input_cls: Any = _MockModelInput,
    datum_cls: Any = _MockDatum,
) -> list[Any]:
    """Build Tinker `cross_entropy` datums whose weighted gradient equals scale * D_KL(q || pi).

    Because D_KL(q || pi) = H(q, pi) - H(q) and H(q) is constant w.r.t. student parameters,
    supervising each choice c with weight `scale * q(c | x)` gives the exact forward-KL gradient.
    """
    datums: list[Any] = []
    for tok_id, prob in zip(choice_token_ids, target_probs):
        w = float(scale) * float(prob)
        if w <= 1e-8:
            continue
        datums.append(
            build_answer_only_sft_datum(
                prompt_ids=prompt_ids,
                choice_token_id=tok_id,
                eos_token_id=eos_token_id,
                token_weight=w,
                model_input_cls=model_input_cls,
                datum_cls=datum_cls,
            )
        )
    return datums


def build_importance_sampling_datum(
    prompt_ids: Sequence[int],
    action_token_id: int,
    eos_token_id: int,
    sampling_logprob: float,
    advantage: float,
    model_input_cls: Any = _MockModelInput,
    datum_cls: Any = _MockDatum,
) -> Any:
    """Build a Tinker `importance_sampling` RL/OPD datum for a single discrete choice rollout."""
    completion = [int(action_token_id), int(eos_token_id)]
    full_seq = [int(t) for t in prompt_ids] + completion
    pad_zeros = [0.0] * (len(prompt_ids) - 1)
    return datum_cls(
        model_input=model_input_cls.from_ints(full_seq[:-1]),
        loss_fn_inputs={
            "target_tokens": full_seq[1:],
            "logprobs": pad_zeros + [float(sampling_logprob), 0.0],
            "advantages": pad_zeros + [float(advantage), 0.0],
        },
    )


def _score_choice_logprobs_tinker(
    sampling_client: Any,
    prompt_ids: Sequence[int],
    choice_token_ids: Sequence[int],
    model_input_cls: Any,
) -> np.ndarray:
    """Compute normalized log-probabilities over the C choice tokens via `compute_logprobs`."""
    raw_lps: list[float] = []
    futures = [
        sampling_client.compute_logprobs(
            model_input_cls.from_ints([*list(prompt_ids), int(tok_id)])
        )
        for tok_id in choice_token_ids
    ]
    for fut in futures:
        seq_lps = fut.result()
        lp = seq_lps[-1] if seq_lps and seq_lps[-1] is not None else -20.0
        raw_lps.append(float(lp))
    arr = np.asarray(raw_lps, dtype=np.float64)
    # Log-softmax over the C candidate choices
    m = float(np.max(arr))
    return arr - (m + math.log(float(np.sum(np.exp(arr - m)))))


def _cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / max(1, warmup_steps)
    progress = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def _extract_loss_metric(fb_result: Any) -> float:
    metrics = getattr(fb_result, "metrics", None) or {}
    if "loss" in metrics:
        return float(metrics["loss"])
    if "loss:sum" in metrics:
        return float(metrics["loss:sum"])
    return 0.0


def _extract_checkpoint_uri(save_result: Any, fallback: str) -> str:
    if isinstance(save_result, dict) and "path" in save_result:
        return str(save_result["path"])
    if hasattr(save_result, "path"):
        return str(save_result.path)
    return fallback


class TinkerDistiller:
    """Managed-GPU distillation trainer powered by Thinking Machines Lab's Tinker API.

    Supports three modes:
      - `off_policy_sft`: EvoDRL Stage 2 hard-stream / split-gold / soft-KL SFT on Tinker.
      - `on_policy_distillation`: Tinker Cookbook On-Policy Distillation (OPD) where a frozen
        Tinker teacher scores on-policy student rollouts (`A = log p_teacher - log p_student`).
      - `stage3_rl`: EvoDRL Stage 3 teacher-anchored few-shot RL on Tinker (combining
        `importance_sampling` RL on D_L^rl with forward-KL vote anchor datums on D_U).
    """

    def __init__(
        self,
        task: TaskAdapter,
        tinker_config: TinkerConfig,
        service_client: Any | None = None,
        system_prompt: str | None = None,
        reward_fn: RewardFn | None = None,
    ) -> None:
        self.task = task
        self.tinker_config = tinker_config
        self.service_client = service_client or create_tinker_service_client(tinker_config)
        self.system_prompt = system_prompt or task.default_system_prompt()
        self.reward_fn: RewardFn = reward_fn or default_binary_reward
        self._model_input_cls, self._datum_cls, self._adam_cls = _import_tinker_types(
            use_mock=tinker_config.use_mock
        )

    def _create_training_client(self) -> tuple[Any, AnswerOnlyFormatter]:
        training_client = self.service_client.create_lora_training_client(
            base_model=self.tinker_config.base_model,
            rank=self.tinker_config.lora_rank,
        )
        tokenizer = training_client.get_tokenizer()
        formatter = AnswerOnlyFormatter(
            task=self.task,
            tokenizer=tokenizer,
            system_prompt=self.system_prompt,
            max_seq_len=self.tinker_config.max_seq_len,
        )
        return training_client, formatter

    def run_off_policy_stage2(
        self,
        stage2_config: Stage2Config,
        sft_gold: Sequence[DecisionExample] | None = None,
        unlabeled_examples: Sequence[DecisionExample] | None = None,
        hard_stream: Sequence[HardPseudoLabel] | None = None,
        supervision_map: dict[str, UnlabeledSupervision] | None = None,
        seed: int = 0,
        output_dir: str | Path | None = None,
    ) -> TinkerDistillResult:
        """Run EvoDRL Stage 2 off-policy distillation on Tinker managed GPUs."""
        rng = random.Random(seed)
        training_client, formatter = self._create_training_client()
        unlabeled_by_id = {ex.example_id: ex for ex in (unlabeled_examples or [])}
        mode = stage2_config.mode

        gold_pool = list(sft_gold or [])
        hard_pool = [r for r in (hard_stream or []) if r.example_id in unlabeled_by_id]
        soft_pool = [
            ex for ex in (unlabeled_examples or []) if supervision_map and ex.example_id in supervision_map
        ]

        warmup_steps = round(stage2_config.steps * stage2_config.warmup_ratio)
        metric_history: list[float] = []

        for step in range(stage2_config.steps):
            datums: list[Any] = []

            if mode == "pure_pseudo":
                if not hard_pool:
                    raise ValueError("pure_pseudo requires non-empty hard_stream")
                rows = [rng.choice(hard_pool) for _ in range(stage2_config.batch_size)]
                for r in rows:
                    ex = unlabeled_by_id[r.example_id].model_copy(update={"label": r.pseudo_label})
                    if stage2_config.permute_candidates:
                        ex, _ = ex.permute_candidates(rng=rng)
                    enc = formatter.encode(ex)
                    datums.append(
                        build_answer_only_sft_datum(
                            enc.prompt_ids,
                            enc.choice_token_ids[int(ex.label)],  # type: ignore[arg-type]
                            enc.eos_token_id,
                            token_weight=1.0,
                            model_input_cls=self._model_input_cls,
                            datum_cls=self._datum_cls,
                        )
                    )

            elif mode in ("split_gold", "all_gold"):
                if not gold_pool or not hard_pool:
                    raise ValueError(f"{mode} requires both sft_gold and hard_stream")
                # Equal stream weighting: 0.5 on gold stream, 0.5 on pseudo stream
                g_weight = 0.5 / max(1, stage2_config.gold_rows_per_step) * stage2_config.batch_size
                p_weight = 0.5 / max(1, stage2_config.pseudo_rows_per_step) * stage2_config.batch_size

                for _ in range(stage2_config.gold_rows_per_step):
                    ex = rng.choice(gold_pool)
                    if stage2_config.permute_candidates:
                        ex, _ = ex.permute_candidates(rng=rng)
                    enc = formatter.encode(ex)
                    datums.append(
                        build_answer_only_sft_datum(
                            enc.prompt_ids,
                            enc.choice_token_ids[int(ex.label)],  # type: ignore[arg-type]
                            enc.eos_token_id,
                            token_weight=g_weight,
                            model_input_cls=self._model_input_cls,
                            datum_cls=self._datum_cls,
                        )
                    )
                for _ in range(stage2_config.pseudo_rows_per_step):
                    r = rng.choice(hard_pool)
                    ex = unlabeled_by_id[r.example_id].model_copy(update={"label": r.pseudo_label})
                    if stage2_config.permute_candidates:
                        ex, _ = ex.permute_candidates(rng=rng)
                    enc = formatter.encode(ex)
                    datums.append(
                        build_answer_only_sft_datum(
                            enc.prompt_ids,
                            enc.choice_token_ids[int(ex.label)],  # type: ignore[arg-type]
                            enc.eos_token_id,
                            token_weight=p_weight,
                            model_input_cls=self._model_input_cls,
                            datum_cls=self._datum_cls,
                        )
                    )

            elif mode == "gold_only":
                if not gold_pool:
                    raise ValueError("gold_only requires non-empty sft_gold")
                for _ in range(stage2_config.batch_size):
                    ex = rng.choice(gold_pool)
                    if stage2_config.permute_candidates:
                        ex, _ = ex.permute_candidates(rng=rng)
                    enc = formatter.encode(ex)
                    datums.append(
                        build_answer_only_sft_datum(
                            enc.prompt_ids,
                            enc.choice_token_ids[int(ex.label)],  # type: ignore[arg-type]
                            enc.eos_token_id,
                            token_weight=1.0,
                            model_input_cls=self._model_input_cls,
                            datum_cls=self._datum_cls,
                        )
                    )

            elif mode == "soft_kd":
                if not soft_pool or supervision_map is None:
                    raise ValueError("soft_kd requires unlabeled_examples and supervision_map")
                for _ in range(stage2_config.batch_size):
                    ex = rng.choice(soft_pool)
                    dist = supervision_map[ex.example_id].get_target_distribution(
                        stage2_config.soft_kd_anchor
                    )
                    if stage2_config.permute_candidates:
                        ex, perm = ex.permute_candidates(rng=rng)
                        dist = permute_distribution(dist, perm)
                    enc = formatter.encode(ex)
                    datums.extend(
                        build_soft_kl_datums(
                            enc.prompt_ids,
                            enc.choice_token_ids,
                            enc.eos_token_id,
                            dist,
                            scale=1.0,
                            model_input_cls=self._model_input_cls,
                            datum_cls=self._datum_cls,
                        )
                    )
            else:
                raise ValueError(f"Unsupported Stage 2 mode for Tinker: {mode}")

            lr = _cosine_lr(step, stage2_config.steps, stage2_config.learning_rate, warmup_steps)
            fb_fut = training_client.forward_backward(datums, loss_fn="cross_entropy")
            opt_fut = training_client.optim_step(self._adam_cls(learning_rate=lr))
            fb_res = fb_fut.result()
            opt_fut.result()
            metric_history.append(_extract_loss_metric(fb_res))

        save_res = training_client.save_state(name=f"stage2_{mode}_seed{seed}").result()
        ckpt_uri = _extract_checkpoint_uri(save_res, fallback=f"tinker://{self.tinker_config.base_model}/stage2")
        res = TinkerDistillResult(
            mode=f"tinker_off_policy_{mode}",
            base_model=self.tinker_config.base_model,
            lora_rank=self.tinker_config.lora_rank,
            steps_completed=stage2_config.steps,
            final_metric=metric_history[-1] if metric_history else 0.0,
            checkpoint_uri=ckpt_uri,
            metric_history=metric_history,
        )
        if output_dir is not None:
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            (out / "tinker_stage2_result.json").write_text(res.model_dump_json(indent=2), encoding="utf-8")
        return res

    def run_on_policy_distillation(
        self,
        unlabeled_examples: Sequence[DecisionExample],
        steps: int | None = None,
        batch_size: int = 16,
        learning_rate: float = 1e-4,
        kl_coef: float | None = None,
        seed: int = 0,
        output_dir: str | Path | None = None,
    ) -> TinkerDistillResult:
        """Run Tinker Cookbook On-Policy Distillation (OPD) with a frozen Tinker teacher.

        On each step:
          1. Snapshot current student as a `SamplingClient`.
          2. Sample on-policy actions `a ~ pi_student(. | x)` on unlabeled contexts D_U.
          3. Score those actions under the frozen Tinker teacher `log pi_teacher(a | x)`.
          4. Set reverse-KL advantage `A = kl_coef * (log pi_teacher(a | x) - log pi_student(a | x))`.
          5. Update student with `forward_backward(..., loss_fn="importance_sampling")` + `optim_step`.
        """
        if not self.tinker_config.teacher_model:
            raise ValueError("tinker.teacher_model must be set for on_policy_distillation")
        if not unlabeled_examples:
            raise ValueError("on_policy_distillation requires non-empty unlabeled_examples")

        rng = random.Random(seed)
        np_rng = np.random.default_rng(seed)
        training_client, formatter = self._create_training_client()
        teacher_client = self.service_client.create_sampling_client(
            base_model=self.tinker_config.teacher_model
        )

        num_steps = steps if steps is not None else self.tinker_config.opd_steps
        beta = kl_coef if kl_coef is not None else self.tinker_config.opd_kl_coef
        metric_history: list[float] = []

        for step in range(num_steps):
            student_sampler = training_client.save_weights_and_get_sampling_client(
                name=f"opd_step_{step}"
            )
            batch = [rng.choice(unlabeled_examples) for _ in range(batch_size)]
            datums: list[Any] = []
            step_kls: list[float] = []

            for ex in batch:
                ex_perm, _ = ex.permute_candidates(rng=rng)
                enc = formatter.encode(ex_perm)
                s_logps = _score_choice_logprobs_tinker(
                    student_sampler, enc.prompt_ids, enc.choice_token_ids, self._model_input_cls
                )
                t_logps = _score_choice_logprobs_tinker(
                    teacher_client, enc.prompt_ids, enc.choice_token_ids, self._model_input_cls
                )
                s_probs = np.exp(s_logps)
                s_probs = s_probs / float(np.sum(s_probs))

                action = int(np_rng.choice(len(enc.choice_token_ids), p=s_probs))
                # Reverse-KL on-policy distillation advantage: log p_teacher - log p_student
                adv = float(beta * (t_logps[action] - s_logps[action]))
                step_kls.append(float(s_logps[action] - t_logps[action]))

                datums.append(
                    build_importance_sampling_datum(
                        prompt_ids=enc.prompt_ids,
                        action_token_id=enc.choice_token_ids[action],
                        eos_token_id=enc.eos_token_id,
                        sampling_logprob=float(s_logps[action]),
                        advantage=adv,
                        model_input_cls=self._model_input_cls,
                        datum_cls=self._datum_cls,
                    )
                )

            fb_fut = training_client.forward_backward(datums, loss_fn="importance_sampling")
            opt_fut = training_client.optim_step(self._adam_cls(learning_rate=learning_rate))
            fb_fut.result()
            opt_fut.result()
            metric_history.append(sum(step_kls) / max(1, len(step_kls)))

        save_res = training_client.save_state(name=f"opd_final_seed{seed}").result()
        ckpt_uri = _extract_checkpoint_uri(save_res, fallback=f"tinker://{self.tinker_config.base_model}/opd")
        res = TinkerDistillResult(
            mode="tinker_on_policy_distillation",
            base_model=self.tinker_config.base_model,
            teacher_model=self.tinker_config.teacher_model,
            lora_rank=self.tinker_config.lora_rank,
            steps_completed=num_steps,
            final_metric=metric_history[-1] if metric_history else 0.0,
            checkpoint_uri=ckpt_uri,
            metric_history=metric_history,
        )
        if output_dir is not None:
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            (out / "tinker_opd_result.json").write_text(res.model_dump_json(indent=2), encoding="utf-8")
        return res

    def run_stage3_anchored_rl(
        self,
        stage3_config: Stage3Config,
        rl_gold: Sequence[DecisionExample],
        unlabeled_examples: Sequence[DecisionExample],
        supervision_map: dict[str, UnlabeledSupervision],
        seed: int = 0,
        output_dir: str | Path | None = None,
    ) -> TinkerDistillResult:
        """Run EvoDRL Stage 3 teacher-anchored few-shot RL on Tinker.

        Combines:
          - `importance_sampling` RL gradient on held-out gold D_L^rl (Exact-PG or GRPO)
          - `cross_entropy` forward-KL anchor gradient on unlabeled D_U weighted by `lambda * q_vote`
        """
        if not rl_gold:
            raise ValueError("Stage 3 Tinker RL requires non-empty rl_gold")

        rng = random.Random(seed)
        np_rng = np.random.default_rng(seed)
        training_client, formatter = self._create_training_client()
        valid_u = [ex for ex in unlabeled_examples if ex.example_id in supervision_map]
        num_steps = (
            stage3_config.max_steps
            if stage3_config.max_steps is not None
            else max(1, (len(rl_gold) * stage3_config.num_passes) // stage3_config.prompt_batch_size)
        )
        metric_history: list[float] = []

        for step in range(num_steps):
            student_sampler = training_client.save_weights_and_get_sampling_client(
                name=f"rl_step_{step}"
            )
            rl_batch = [rng.choice(rl_gold) for _ in range(stage3_config.prompt_batch_size)]
            rl_datums: list[Any] = []
            step_rewards: list[float] = []

            for ex in rl_batch:
                ex_use = ex.permute_candidates(rng=rng)[0] if stage3_config.permute_candidates else ex
                enc = formatter.encode(ex_use)
                s_logps = _score_choice_logprobs_tinker(
                    student_sampler, enc.prompt_ids, enc.choice_token_ids, self._model_input_cls
                )
                s_probs = np.exp(s_logps)
                s_probs = s_probs / float(np.sum(s_probs))
                rewards = np.array(
                    [float(self.reward_fn(ex_use, c)) for c in range(ex_use.num_candidates)],
                    dtype=np.float64,
                )

                if stage3_config.algorithm == "exact_pg":
                    exp_r = float(np.sum(s_probs * rewards))
                    step_rewards.append(exp_r)
                    # Analytical expected reward gradient over all C choices
                    for c, tok_id in enumerate(enc.choice_token_ids):
                        adv = float(s_probs[c] * (rewards[c] - exp_r))
                        rl_datums.append(
                            build_importance_sampling_datum(
                                enc.prompt_ids,
                                tok_id,
                                enc.eos_token_id,
                                sampling_logprob=float(s_logps[c]),
                                advantage=adv,
                                model_input_cls=self._model_input_cls,
                                datum_cls=self._datum_cls,
                            )
                        )
                else:
                    # GRPO n-rollout group-normalized advantages
                    n = stage3_config.grpo_num_rollouts
                    actions = np_rng.choice(len(enc.choice_token_ids), size=n, replace=True, p=s_probs)
                    r_samp = rewards[actions]
                    mean_r = float(np.mean(r_samp))
                    std_r = float(np.std(r_samp))
                    step_rewards.append(mean_r)
                    for a, r_val in zip(actions, r_samp):
                        adv = (float(r_val) - mean_r) / (std_r + 1e-8) if std_r > 1e-6 else 0.0
                        rl_datums.append(
                            build_importance_sampling_datum(
                                enc.prompt_ids,
                                enc.choice_token_ids[int(a)],
                                enc.eos_token_id,
                                sampling_logprob=float(s_logps[int(a)]),
                                advantage=adv,
                                model_input_cls=self._model_input_cls,
                                datum_cls=self._datum_cls,
                            )
                        )

            # Accumulate RL gradient on D_L^rl
            rl_fut = training_client.forward_backward(rl_datums, loss_fn="importance_sampling")

            # Accumulate forward-KL anchor gradient on D_U toward q_vote / q_mix
            anchor_fut = None
            if stage3_config.anchor_kl_weight > 0.0 and valid_u:
                anchor_datums: list[Any] = []
                for _ in range(stage3_config.unlabeled_batch_size):
                    u_ex = rng.choice(valid_u)
                    dist = supervision_map[u_ex.example_id].get_target_distribution(
                        stage3_config.anchor_type
                    )
                    if stage3_config.permute_candidates:
                        u_ex, perm = u_ex.permute_candidates(rng=rng)
                        dist = permute_distribution(dist, perm)
                    enc = formatter.encode(u_ex)
                    anchor_datums.extend(
                        build_soft_kl_datums(
                            enc.prompt_ids,
                            enc.choice_token_ids,
                            enc.eos_token_id,
                            dist,
                            scale=stage3_config.anchor_kl_weight,
                            model_input_cls=self._model_input_cls,
                            datum_cls=self._datum_cls,
                        )
                    )
                anchor_fut = training_client.forward_backward(anchor_datums, loss_fn="cross_entropy")

            opt_fut = training_client.optim_step(self._adam_cls(learning_rate=stage3_config.learning_rate))
            rl_fut.result()
            if anchor_fut is not None:
                anchor_fut.result()
            opt_fut.result()
            metric_history.append(sum(step_rewards) / max(1, len(step_rewards)))

        save_res = training_client.save_state(name=f"stage3_rl_seed{seed}").result()
        ckpt_uri = _extract_checkpoint_uri(save_res, fallback=f"tinker://{self.tinker_config.base_model}/stage3")
        res = TinkerDistillResult(
            mode=f"tinker_stage3_{stage3_config.algorithm}",
            base_model=self.tinker_config.base_model,
            lora_rank=self.tinker_config.lora_rank,
            steps_completed=num_steps,
            final_metric=metric_history[-1] if metric_history else 0.0,
            checkpoint_uri=ckpt_uri,
            metric_history=metric_history,
        )
        if output_dir is not None:
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            (out / "tinker_stage3_result.json").write_text(res.model_dump_json(indent=2), encoding="utf-8")
        return res
