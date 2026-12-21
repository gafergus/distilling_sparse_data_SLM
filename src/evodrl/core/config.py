"""Configuration dataclasses / Pydantic models for the full EvoDRL pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from evodrl.core.presets import get_preset


class LLMBackendConfig(BaseModel):
    """Configuration for the frozen black-box teacher LLM in Stage 1.

    Tip: Set `preset` to one of the built-in free big-model presets (e.g.,
    'gemini_flash_free', 'groq_llama70b', 'openrouter_free', 'github_models_free',
    'ollama_local', or 'mock') to auto-fill provider, model, api_base, and api_key_env.
    """

    preset: str | None = None
    provider: Literal["openai_compatible", "gemini", "mock"] = "openai_compatible"
    model: str = "deepseek-v4.1-flash"
    api_base: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float = 0.7
    eval_temperature: float = 0.0
    initial_max_tokens: int = 4096
    retry_max_tokens: int = 16384
    max_concurrency: int = 8
    timeout_seconds: float = 120.0

    @model_validator(mode="after")
    def _apply_preset(self) -> LLMBackendConfig:
        if self.preset is None:
            return self
        p = get_preset(self.preset)
        fields_set = self.model_fields_set
        if "provider" not in fields_set:
            self.provider = p.provider
        if "model" not in fields_set:
            self.model = p.model
        if "api_base" not in fields_set:
            self.api_base = p.api_base
        if "api_key_env" not in fields_set:
            self.api_key_env = p.api_key_env
        return self


class TaskConfig(BaseModel):
    """Task adapter configuration for any C-way contextual decision problem."""

    task_type: Literal["generic", "recommendation", "classification", "multiple_choice_qa"] = (
        "generic"
    )
    task_name: str = "contextual_decision"
    system_prompt: str = (
        "You are an expert decision assistant. Given the context and candidate options, "
        "select the single best option. Respond with ONLY the option number."
    )
    context_label: str = "Context"
    candidates_label: str = "Candidates"
    choice_style: Literal["numeric", "alpha"] = "numeric"
    fixed_candidates: list[str] | None = None


class Stage1Config(BaseModel):
    """Stage 1 (Evolve): Self-evolving black-box teacher portfolio & full-D_U annotation."""

    llm: LLMBackendConfig = Field(default_factory=LLMBackendConfig)
    num_rounds: int = 4
    candidates_per_round: int = 4
    seeds: list[int] = Field(default_factory=lambda: [0, 1])
    num_few_shot: int = 3
    error_sample_size: int = 8
    dev_eval_limit: int | None = None
    laplace_alpha: float = 0.5
    calibrate_dev_soft_targets: bool = True
    calibration_l2_reg: float = 1.0
    max_teachers: int | None = None


class Stage2Config(BaseModel):
    """Stage 2 (Distill): Hard-stream multi-teacher distillation with gold isolation."""

    model_name_or_path: str = "Qwen/Qwen3.5-0.8B-Base"
    mode: Literal["pure_pseudo", "split_gold", "all_gold", "gold_only", "soft_kd"] = "split_gold"
    soft_kd_anchor: Literal["calibrated_soft", "smoothed_votes"] = "calibrated_soft"
    steps: int = 792
    batch_size: int = 16
    gold_rows_per_step: int = 4
    pseudo_rows_per_step: int = 12
    learning_rate: float = 1e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    max_grad_norm: float = 1.0
    max_seq_len: int = 2048
    bf16: bool = True
    permute_candidates: bool = True
    seeds: list[int] = Field(default_factory=lambda: [0, 1, 2])
    split_seed: int = 0
    sft_gold_fraction: float = 0.5
    save_every_steps: int = 200
    use_lora: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    # Optional ablation: explicit latent strategy routing (RQ3 negative finding)
    enable_latent_routing: bool = False
    num_strategy_tags: int = 3
    mi_reg_weight: float = 0.1


class Stage3Config(BaseModel):
    """Stage 3 (Reinforce): Teacher-anchored few-shot RL."""

    algorithm: Literal["exact_pg", "grpo", "gold_ce"] = "exact_pg"
    anchor_type: Literal["smoothed_votes", "calibrated_soft", "self_ensemble_mix"] = (
        "smoothed_votes"
    )
    anchor_kl_weight: float = 0.5  # lambda in Eq. (2)
    ref_kl_weight: float = 1e-3  # beta_ref
    self_ensemble_mix_weight: float = 0.5  # gamma in Eq. (4)
    learning_rate: float = 2e-6
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    prompt_batch_size: int = 64
    mini_batch_size: int = 16
    unlabeled_batch_size: int = 64
    num_passes: int = 3  # ~3 passes over D_L^rl (18 steps for 400 rows, 37 for 800)
    max_steps: int | None = None  # If set, overrides num_passes calculation
    grpo_num_rollouts: int = 8
    grpo_clip_eps: float = 0.2
    exact_pg_normalize_adv: bool = False  # Paper uses unnormalized exact PG
    bf16: bool = True
    permute_candidates: bool = True
    ema_decay: float | None = None
    save_every_steps: int = 0
    gold_memorization_warn_threshold: float = 0.80


class TinkerConfig(BaseModel):
    """Configuration for Thinking Machines Lab's Tinker managed-GPU distillation API.

    Reference: https://tinker-docs.thinkingmachines.ai/cookbook/recipes/distillation/
    """

    enabled: bool = False
    mode: Literal["off_policy_sft", "on_policy_distillation", "stage3_rl"] = "off_policy_sft"
    base_model: str = "Qwen/Qwen3.5-4B"
    teacher_model: str | None = "Qwen/Qwen3.5-9B"
    lora_rank: int = 32
    max_seq_len: int = 2048
    opd_steps: int = 50
    opd_kl_coef: float = 1.0
    api_key_env: str = "TINKER_API_KEY"
    use_mock: bool = False


class EvalConfig(BaseModel):
    """Evaluation, paired cluster bootstrap, and diagnostic settings."""

    batch_size: int = 32
    tta_permutations: int = 0  # 0 = original order only; e.g. 5 for TTA5
    bootstrap_resamples: int = 10000
    bootstrap_seed: int = 42
    run_dedup_eval: bool = True
    run_candidate_only_diagnostic: bool = True


class EvoDRLConfig(BaseModel):
    """Top-level configuration for an end-to-end EvoDRL experiment."""

    experiment_name: str = "evodrl_experiment"
    output_dir: str = "./outputs/evodrl_experiment"
    labeled_fit_path: str | None = None
    labeled_dev_path: str | None = None
    labeled_all_path: str | None = None
    dev_fraction: float = 0.2
    unlabeled_path: str | None = None
    eval_path: str | None = None
    task: TaskConfig = Field(default_factory=TaskConfig)
    stage1: Stage1Config = Field(default_factory=Stage1Config)
    stage2: Stage2Config = Field(default_factory=Stage2Config)
    stage3: Stage3Config = Field(default_factory=Stage3Config)
    tinker: TinkerConfig = Field(default_factory=TinkerConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> EvoDRLConfig:
        with Path(path).open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls.model_validate(raw)

    def to_yaml(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(self.model_dump(mode="json"), f, sort_keys=False)
