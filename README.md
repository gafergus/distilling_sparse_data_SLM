# `distilling_sparse_data_SLM` (EvoDRL)

A general-purpose, domain-agnostic implementation of **EvoDRL: Evolve, Distill, and Reinforce** ([arXiv:2612.24603](https://arxiv.org/abs/2612.24603)) for compressing self-evolving black-box frontier LLM teacher portfolios into compact Small Language Models (SLMs, e.g., `0.8B`) under sparse labeled feedback ($\sim 1{,}000$ examples).

While the original paper evaluates EvoDRL on 11-domain recommendation, this package generalizes **all of the machinery** to **any $C$-way contextual decision application** ($C \ge 2$): classification, clinical triage, financial decision making, intent/support routing, multiple-choice QA, ranking/selection, and recommendation.

---

## Core Architecture (All 3 Stages + Diagnostics)

| Stage | Module | Paper Machinery Implemented |
|---|---|---|
| **Stage 1: Evolve** | `evodrl.stage1` | Multi-round, multi-seed black-box AutoResearch loop evolving `DecisionProgram`s (system prompt, context template, few-shot example-selection rule, pre-answer guidance); strict normalized SHA-256 hash deduplication; full-$\mathcal{D}_U$ uniform annotation with truncation-consistent retry (`4096 -> 16384` tokens); per-teacher hard stream ($\mathcal{D}_U^{\text{hard}}$), Laplace-smoothed vote counts ($q_{\text{vote}}$, $\alpha=0.5$), optional dev-calibrated soft targets ($q_{\text{calib}}$), and Oracle headroom ($H = \mathrm{Oracle} - \mathrm{Best}$) reporting. |
| **Stage 2: Distill** | `evodrl.stage2` | Answer-only SFT supervising strictly `[choice_token, EOS]` with random candidate-order permutations each epoch; **strict Gold Isolation** (`pure_pseudo` reserving all gold for Stage 3, or entity-disjoint domain-stratified `split_gold` with verified zero entity overlap and 4-gold + 12-pseudo equal stream weighting); byte-identical chat-template tokenization and automatic `<\|im_end\|>` EOS patching; optional ablations (`all_gold`, `gold_only`, `soft_kd`, and explicit `LatentStrategyRouter` with MI regularization). |
| **Stage 3: Reinforce** | `evodrl.stage3` | Teacher-anchored few-shot RL minimizing $\mathcal{L}_{\text{RL}}(\theta; \mathcal{D}_L^{\text{rl}}) + \beta_{\text{ref}} D_{\text{KL}}(\pi_\theta \| \pi_{\text{KD}}) + \lambda\, \mathbb{E}_{x \sim \mathcal{D}_U}[D_{\text{KL}}(q_{\mathcal{D}_U}(\cdot\|x) \| \pi_\theta(\cdot\|x))]$. Supports **Exact Policy Gradient** (analytical $C$-choice expected reward + exact ref KL, zero sampling variance), **GRPO** ($n$ rollouts, clipped surrogate, group advantages), **Two-Round Blind Self-Ensemble Mixing** ($q_{\text{mix}} = 0.5\,q_{\text{vote}} + 0.5\,\bar{\pi}_{\text{RL1}}$ strictly on $\mathcal{D}_U$), custom reward functions, optional EMA, and automatic **Gold-Memorization Trap** detection. |
| **Eval & Diagnostics** | `evodrl.eval` | Multi-domain Macro Hit@1, entity-deduplicated evaluation (`Dedup`), Test-Time Permutation Augmentation (`TTA-K`), paired within-domain entity-cluster bootstrap ($B=10{,}000$ resamples, 95% CI, two-sided $p$-value), and RQ3 **Candidate-Only Shortcut** + **Gold-Memorization** diagnostics. |

---

## Installation

```bash
pip install -e .

# With HuggingFace Transformers + OpenAI/DeepSeek/vLLM + Gemini + PEFT:
pip install -e ".[all]"

# For development & tests:
pip install -e ".[dev]"
```

---

## Quickstart (Runs on CPU in Seconds)

Run the end-to-end 3-stage synthetic demo (no API keys or GPU required):

```bash
python examples/quickstart_synthetic.py
```

---

## Adapting to Any Application

Format your labeled set ($\mathcal{D}_L$, ~500–1,000 rows) and unlabeled set ($\mathcal{D}_U$, e.g., 5,000–10,000 rows) as JSONL of `DecisionExample` objects:

```json
{
  "example_id": "case_001",
  "context": "Patient presents with acute substernal chest pain radiating to left arm...",
  "candidates": [
    "ESI-1: Immediate life-saving intervention",
    "ESI-2: High risk / severe pain / altered mental status",
    "ESI-3: Urgent, multiple resources needed",
    "ESI-4/5: Less urgent / non-urgent"
  ],
  "label": 0,
  "domain": "cardiology",
  "entity_id": "patient_4821"
}
```

- `label` is `0`-indexed for labeled rows and `null` (or omitted) for unlabeled $\mathcal{D}_U$.
- `entity_id` (user, patient, account, session, etc.) is used to enforce **zero-overlap entity-disjoint Gold Isolation** between Stage 2 SFT and Stage 3 RL, and for **entity-cluster bootstrap** and **Dedup** evaluation.
- `rewards` (optional `list[float]` of length $C$) or a custom `reward_fn(example, action) -> float` lets you use graded or cost-sensitive rewards beyond binary exact match.

---

## CLI Usage

Run the full 3-stage pipeline from a YAML config:

```bash
# Primary Single-Round Recipe (Split-Gold + Exact-PG + Vote-KL)
evodrl run-all --config examples/recommendation_split_gold_exact_pg.yaml

# Two-Round Self-Distilled Recipe (Pure-Pseudo + GRPO + Self-Ensemble/Vote-KL)
evodrl run-all --config examples/pure_pseudo_self_distilled_grpo.yaml

# General Application Example (Clinical Triage)
evodrl run-all --config examples/clinical_triage.yaml
```

Or run individual stages step-by-step:

```bash
evodrl evolve        --config config.yaml
evodrl annotate      --config config.yaml --portfolio outputs/stage1/portfolio.json
evodrl distill       --config config.yaml --hard-stream outputs/stage1/hard_stream.jsonl --seed 0
evodrl reinforce     --config config.yaml --stage2-checkpoint outputs/stage2/seed_0/final --supervision outputs/stage1/unlabeled_supervision.jsonl --seed 0
evodrl self-ensemble --config config.yaml --checkpoints outputs/stage3_r1/seed_0/final outputs/stage3_r1/seed_1/final outputs/stage3_r1/seed_2/final --base-supervision outputs/stage1/unlabeled_supervision.jsonl --output outputs/self_ens.jsonl
evodrl evaluate      --config config.yaml --checkpoint outputs/stage3/seed_0/final
```

---

## Paper Recipe Mapping

| Paper Recipe (arXiv:2612.24603) | `stage2.mode` | `stage3.algorithm` | `stage3.anchor_type` |
|---|---|---|---|
| **Split-Gold Exact-PG + Vote-KL** (Primary 1-Round) | `split_gold` | `exact_pg` | `smoothed_votes` |
| **Self-Distilled Vote-RL** (2-Round GRPO) | `pure_pseudo` | `grpo` | `self_ensemble_mix` |
| Single-Round Vote-KL RL | `pure_pseudo` | `grpo` | `smoothed_votes` |
| Calib-Soft KL RL | `pure_pseudo` | `grpo` | `calibrated_soft` |
| Pure GRPO ($\lambda=0$ ablation) | `pure_pseudo` | `grpo` | `smoothed_votes` (`anchor_kl_weight: 0.0`) |
| Continued Gold CE ablation | `pure_pseudo` | `gold_ce` | `smoothed_votes` (`anchor_kl_weight: 0.0`) |
| 22-Teacher Calib. Soft-KD ablation | `soft_kd` | — | — |
| Explicit Latent Routing w/ MI (RQ3) | `pure_pseudo` (`enable_latent_routing: true`) | `grpo` | `smoothed_votes` |

---

## Citation

If you use this implementation, please cite the original EvoDRL paper:

```bibtex
@article{bian2026evodrl,
  title={EvoDRL: Evolve, Distill, and Reinforce --- From Self-Evolving LLM Portfolios to Compact Students under Sparse Feedback},
  author={Bian, Junyi and Yang, Chenghao and Wu, Haipang and Wang, Qiang and Sang, Jitao},
  journal={arXiv preprint arXiv:2612.24603},
  year={2026}
}
```
