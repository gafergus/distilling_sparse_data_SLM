# `distilling_sparse_data_SLM` (EvoDRL)

Train a **tiny, fast, cheap Small Language Model (SLM)** (e.g., `0.5B–0.8B` parameters that runs on a laptop or a single small GPU) to match or beat a **huge frontier LLM** on *your* specific decision task — even when you only have **a few hundred labeled examples**.

This repository is a general-purpose, domain-agnostic implementation of **EvoDRL: Evolve, Distill, and Reinforce** ([arXiv:2612.24603](https://arxiv.org/abs/2612.24603)). While the paper tests it on recommendation, this codebase works for **any $C$-way decision problem**: support ticket routing, clinical triage, financial classification, content moderation, intent routing, multiple-choice QA, or product recommendation.

---

## 1. New to Distillation? Plain-English Intuition

Suppose you want to automatically route incoming customer support tickets (or triage patients, or classify financial filings, or pick the next product to recommend):

- **The Big Model ("Teacher")** — e.g., Gemini, Llama 3.3 70B, DeepSeek, or GPT-4o — is smart right out of the box, **but it is too slow and expensive** to call on every single production request.
- **The Small Model ("Student")** — e.g., `Qwen2.5-0.5B` or `Qwen3.5-0.8B` — is **30–100× cheaper and faster** to run, **but it isn't smart enough** out of the box, and if you only fine-tune it on your ~500–1,000 real labeled examples, it quickly memorizes them and performs poorly on new data.
- **Knowledge Distillation** simply means: *use the smart Big Teacher offline to generate training labels on thousands of **unlabeled** examples you already have lying around, and train the Small Student to imitate the Teacher.*

### Why EvoDRL Works Better Than Plain Distillation

Plain distillation asks *one* prompt of a big model and stops. **EvoDRL** adds three key upgrades using the exact same small labeled dataset ($\mathcal{D}_L$, ~500–1,000 rows) + a larger unlabeled dataset ($\mathcal{D}_U$, e.g., 5,000–10,000 rows):

```
Scarce Labeled Data (D_L)            Abundant Unlabeled Data (D_U)
  e.g., 800 fit + 200 dev              e.g., 5,000–10,000 raw inputs
          │                                       │
          ▼                                       │
┌──────────────────────────────────────────┐      │
│  STAGE 1: EVOLVE (Big Black-Box Teacher) │      │
│  Automatically evolves a committee of K  │      │
│  distinct prompt strategies (teachers)   │      │
│  that think differently & complement     │      │
│  each other.                             │      │
└───────────────────┬──────────────────────┘      │
                    │  Every teacher labels       │
                    └─────────────►  ALL of D_U ◄─┘
                                         │
              ┌──────────────────────────┴──────────────────────────┐
              ▼                                                     ▼
   Hard Pseudo-Label Stream                             Laplace-Smoothed Teacher
   (every teacher's raw picks)                          Vote Distributions q_vote
              │                                                     │
              ▼                                                     │
┌──────────────────────────────────────────┐                        │
│  STAGE 2: DISTILL (Small Student SLM)    │                        │
│  Fine-tunes the 0.5B–0.8B student on the │                        │
│  multi-teacher hard stream while keeping │                        │
│  half (or all) of the real gold labels   │                        │
│  STRICTLY HIDDEN ("Gold Isolation").     │                        │
└───────────────────┬──────────────────────┘                        │
                    │  Distilled Student                            │
                    ▼                                               │
┌──────────────────────────────────────────┐                        │
│  STAGE 3: REINFORCE (Few-Shot RL)        │◄───────────────────────┘
│  Polishes the student on the HIDDEN real │   Anchored by forward KL toward
│  gold labels using Exact Policy Gradient │   teacher votes on D_U so it
│  or GRPO — so it improves on real ground │   doesn't forget what it learned!
│  truth without overfitting!              │
└───────────────────┬──────────────────────┘
                    ▼
        Deployed Compact SLM (fast, cheap, single-pass inference)
```

---

## 2. Connect to FREE Big Models for Testing

You do **not** need a paid API key to test Stage 1. This repo includes built-in presets for free big-model tiers and local Ollama:

| Preset Name | Big Teacher Model | Cost / Free Tier | Env Var Needed | Where to Get Free Key |
|---|---|---|---|---|
| `mock` | Offline mock teacher | **100% Free, Offline** | *(none)* | Runs immediately with no network |
| `gemini_flash_free` | `gemini-2.5-flash` | **Free Tier** (no card required) | `GEMINI_API_KEY` | https://aistudio.google.com/apikey |
| `groq_llama70b` | `llama-3.3-70b-versatile` (70B!) | **Free Tier** (very fast) | `GROQ_API_KEY` | https://console.groq.com/keys |
| `openrouter_free` | `meta-llama/llama-3.3-70b-instruct:free` | **Free `:free` routes** | `OPENROUTER_API_KEY` | https://openrouter.ai/keys |
| `openrouter_deepseek_free` | `deepseek/deepseek-r1:free` | **Free `:free` route** | `OPENROUTER_API_KEY` | https://openrouter.ai/keys |
| `github_models_free` | `gpt-4o-mini` | **Free prototyping tier** | `GITHUB_TOKEN` | https://github.com/marketplace/models |
| `ollama_local` | `qwen2.5:14b` (or any local model) | **100% Free, Local, Unlimited** | *(none)* | https://ollama.com/download |

### Quick Install & Test Your Free Big Model in 30 Seconds

```bash
# 1. Install the package (+ optional providers you want to use)
pip install -e ".[all]"

# 2. See all built-in free presets
evodrl list-presets

# 3. Test a connection (example: Google Gemini free tier)
export GEMINI_API_KEY="your-free-key"
evodrl test-connection --preset gemini_flash_free

# Or test Groq's free 70B Llama model:
export GROQ_API_KEY="your-free-key"
evodrl test-connection --preset groq_llama70b

# Or test a 100% local Ollama model:
ollama pull qwen2.5:14b
evodrl test-connection --preset ollama_local
```

---

## 3. Guided Model Example (Support Ticket Routing)

Run [examples/walkthrough_support_routing.py](examples/walkthrough_support_routing.py) to watch all 3 stages execute on a concrete **Customer Support Ticket Routing** task (4 departments: *Billing & Refunds*, *Account Security*, *Technical Bug*, *Feature Request*) and then predict on a brand-new ticket:

```bash
# Option A: Instant 10-second offline CPU demo (no API keys, no GPU)
python examples/walkthrough_support_routing.py

# Option B: Use a REAL FREE big teacher (Gemini 2.5 Flash or Groq Llama 70B)
export GEMINI_API_KEY="your-free-key"
python examples/walkthrough_support_routing.py --preset gemini_flash_free

# Option C: Distill into a REAL compact HuggingFace SLM (e.g., Qwen 0.5B or 0.8B)
python examples/walkthrough_support_routing.py \
  --preset gemini_flash_free \
  --student Qwen/Qwen2.5-0.5B-Instruct \
  --device cuda   # or mps on Apple Silicon, or cpu
```

Ready-to-use YAML configs for free teachers are also provided in `examples/`:
- [examples/free_gemini_teacher.yaml](examples/free_gemini_teacher.yaml) — Gemini 2.5 Flash free tier → Qwen SLM
- [examples/free_groq_llama70b_teacher.yaml](examples/free_groq_llama70b_teacher.yaml) — Groq Llama 3.3 70B free tier → Qwen SLM
- [examples/free_ollama_local_teacher.yaml](examples/free_ollama_local_teacher.yaml) — Local Ollama → Qwen SLM
- [examples/tinker_off_policy_distillation.yaml](examples/tinker_off_policy_distillation.yaml) — Managed-GPU Stage 2 distillation on **Tinker** (no local GPU needed)
- [examples/tinker_on_policy_distillation.yaml](examples/tinker_on_policy_distillation.yaml) — **Tinker Cookbook On-Policy Distillation (OPD)** (`Qwen3.5-9B` → `Qwen3.5-4B`)
- [examples/clinical_triage.yaml](examples/clinical_triage.yaml) — 4-class clinical triage example
- [examples/recommendation_split_gold_exact_pg.yaml](examples/recommendation_split_gold_exact_pg.yaml) — Paper's primary 1-round recipe
- [examples/pure_pseudo_self_distilled_grpo.yaml](examples/pure_pseudo_self_distilled_grpo.yaml) — Paper's 2-round self-distilled GRPO recipe

---

## 4. Detailed Outline: What Every Single Component Does

If you have never worked with distillation or RL before, here is a plain-English map of **every folder and file** in `src/evodrl/`.

### `src/evodrl/core/` — Shared Foundation
- **`schema.py`** — Defines `DecisionExample`, the universal data format for *any* application:
  - `context`: the text input (a support ticket, patient chart, user history, news article, question).
  - `candidates`: the list of $C$ possible answers/choices ($C \ge 2$).
  - `label`: the true answer (`0..C-1`) for labeled data, or `None` for unlabeled data.
  - `domain`: optional category/subgroup (used to compute balanced Macro Hit@1 across domains).
  - `entity_id`: optional user/customer/patient ID (used to prevent data leakage between training and RL/evaluation).
  - Also implements **candidate-order permutation** (shuffling answer choices during training so the student never cheats by memorizing "Option 1 is usually right") and **Laplace vote smoothing** ($q_{\text{vote}}$).
- **`tasks.py`** — Adapts `DecisionExample` into clean prompts and parses a big LLM's text output back into a choice index (`0..C-1`). Includes `GenericChoiceTask`, `RecommendationTask`, `ClassificationTask`, and `MultipleChoiceQATask`, plus custom `reward_fn` hooks if your task uses graded or cost-sensitive rewards instead of 0/1 accuracy.
- **`presets.py`** — One-line registry of free big-model teachers (`gemini_flash_free`, `groq_llama70b`, `openrouter_free`, `openrouter_deepseek_free`, `github_models_free`, `ollama_local`, `mock`).
- **`llm_backend.py`** — Talks to any black-box teacher LLM (OpenAI-compatible APIs, Google Gemini, Ollama, or Mock) using text outputs only (no logprobs needed). Implements the paper's **truncation-consistent retry**: if a 4,096-token response gets cut off mid-thought, it automatically retries once with 16,384 tokens.
- **`formatting.py`** — Guarantees **byte-identical chat-template tokenization** across Stage 2 SFT, Stage 3 RL, and Evaluation (preventing silent train/inference bugs), patches missing `<|im_end|>` EOS tokens on base models, and builds answer-only loss masks so training focuses 100% on predicting the choice token + EOS.
- **`splitting.py`** — Enforces **Gold Isolation** between Stage 2 and Stage 3:
  - `pure_pseudo`: hides *all* real gold labels from Stage 2 so Stage 3 RL gets 100% of them fresh.
  - `split_gold`: splits gold labels 50/50 by domain and **whole entity** (`entity_id`) with verified *zero entity overlap*, giving half to Stage 2 SFT and holding the other half unseen for Stage 3 RL.
  - Also includes `deduplicate_eval_by_entity` (leakage-free evaluation) and `DataSanitizer` (filters empty/duplicate/corrupted records).
- **`config.py`** — Pydantic + YAML configuration models (`EvoDRLConfig`, `Stage1Config`, `Stage2Config`, `Stage3Config`, `EvalConfig`).

### `src/evodrl/stage1/` — Stage 1: Evolve a Committee of Big Teachers
- **`program.py`** — Represents a single evolved teacher strategy (`DecisionProgram`): its system prompt, context template, few-shot example-selection rule (`none`, `random`, `domain_matched`, `tfidf_similar`, `recent`), and pre-answer guidance. Computes a **normalized SHA-256 hash** so duplicate prompt variants never inflate the teacher count.
- **`evolve.py`** — Runs the multi-round evolutionary search (`PortfolioEvolver`). Instead of throwing away runner-up prompts, it **keeps every distinct prompt strategy discovered** across rounds and seeds. Computes **Portfolio Oracle Headroom** ($H = \mathrm{Oracle} - \mathrm{Best}$) — how much extra accuracy is unlocked when different teachers solve different subsets of examples.
- **`annotate.py`** — Runs every frozen teacher in the portfolio over **every unlabeled example** in $\mathcal{D}_U$ (`PortfolioAnnotator`, with concurrency and automatic resume). Outputs two supervision files:
  1. `hard_stream.jsonl` ($\mathcal{D}_U^{\text{hard}}$): every individual `(example, teacher_pick)` pair — used to train Stage 2.
  2. `unlabeled_supervision.jsonl`: per-example teacher vote counts $v(x)$, **Laplace-smoothed vote probabilities** $q_{\text{vote}}(c \mid x) = \frac{v_c(x) + \alpha}{\sum_{c'} v_{c'}(x) + C\alpha}$ ($\alpha=0.5$) — used to anchor Stage 3 RL — plus optional dev-calibrated soft targets $q_{\text{calib}}$ for ablations.

### `src/evodrl/stage2/` — Stage 2: Distill into a Compact Student SLM
- **`student.py`** — Wraps any HuggingFace causal LM (`Qwen/Qwen3.5-0.8B-Base`, `Qwen/Qwen2.5-0.5B-Instruct`, Llama, Gemma, etc., with optional LoRA) as well as `TinyCausalLM` (`tiny-debug`) for instant CPU tests. Extracts exact choice logits, computes answer-only cross-entropy and soft forward-KL losses, saves clean native checkpoints, and includes the optional `LatentStrategyRouter` (RQ3 ablation).
- **`distill.py`** — Trains the compact student (`Stage2Distiller`) using AdamW + cosine schedule + random candidate permutations each epoch. Supports all paper regimes: `split_gold` (4 gold + 12 pseudo rows/step with equal stream weighting), `pure_pseudo` (16 pseudo rows/step, 0 gold), `all_gold`, `gold_only`, and `soft_kd`.

- **`tinker_distill.py`** — Managed-GPU distillation backend using Thinking Machines Lab's **Tinker API** ([Tinker Distillation Cookbook](https://tinker-docs.thinkingmachines.ai/cookbook/recipes/distillation/)). Lets you train compact LoRA students without a local GPU in three modes:
  1. **Off-Policy Stage 2 (`off_policy_sft`)**: Hard-stream, Split-Gold, or Soft-KL distillation using Tinker `Datum` + `cross_entropy`.
  2. **On-Policy Distillation (`on_policy_distillation`)**: Student samples on-policy rollouts on $\mathcal{D}_U$, a frozen Tinker teacher scores them via `compute_logprobs`, and the student updates via `importance_sampling` with reverse-KL advantages $A = \log p_{\text{teacher}} - \log p_{\text{student}}$.
  3. **Stage 3 Vote-Anchored RL (`stage3_rl`)**: Combines `importance_sampling` RL on held-out gold $\mathcal{D}_L^{\text{rl}}$ with forward-KL vote anchor datums on $\mathcal{D}_U$.

### `src/evodrl/stage3/` — Stage 3: Teacher-Anchored Few-Shot RL
- **`reinforce.py`** — Refines the Stage 2 student on the **held-out gold labels** $\mathcal{D}_L^{\text{rl}}$ while anchoring its predictions on unlabeled $\mathcal{D}_U$ via forward KL toward $q_{\text{vote}}$ (so the student gains from real ground truth without forgetting the broad knowledge it distilled in Stage 2):
  $$\mathcal{L}_{\text{Stage3}}(\theta) = \mathcal{L}_{\text{RL}}(\theta; \mathcal{D}_L^{\text{rl}}) + \beta_{\text{ref}}\, D_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{KD}}) + \lambda\, \mathbb{E}_{x \sim \mathcal{D}_U}\!\big[D_{\text{KL}}(q_{\mathcal{D}_U}(\cdot \mid x) \,\|\, \pi_\theta(\cdot \mid x))\big]$$
  Supports **Exact Policy Gradient** (`exact_pg` — analytical expected reward over all $C$ choices with zero sampling noise), **GRPO** (`grpo` — $n$ rollouts with group-normalized advantages), and **Continued Gold CE** (`gold_ce` ablation). Automatically warns if step-1 reward is too high (**Gold-Memorization Trap**).
- **`anchors.py`** — Implements the paper's **Two-Round Blind Self-Ensemble** (`build_self_ensemble_supervision`): averages predictions of Round-1 RL checkpoints strictly on unlabeled $\mathcal{D}_U$ (never touching test data) and blends them 50/50 with teacher votes: $q_{\text{mix}} = 0.5\,q_{\text{vote}} + 0.5\,\bar{\pi}_{\text{RL1}}$.

### `src/evodrl/eval/` — Evaluation & Safety Diagnostics
- **`metrics.py`** — Computes multi-domain **Macro Hit@1**, **Micro Hit@1**, **Entity-Deduplicated (`Dedup`)** accuracy, **Test-Time Permutation Augmentation (`TTA-K`)**, and **Paired Within-Domain Entity-Cluster Bootstrap** ($B = 10{,}000$ resamples, 95% CI, two-sided $p$-value) to verify Stage 3 genuinely improved over its own Stage 2 checkpoint.
- **`diagnostics.py`** — Implements the paper's RQ3 sanity checks:
  - `candidate_only_shortcut_check`: strips all input context and checks whether the model can still guess answers on your dev set (detecting hidden dataset shortcuts!).
  - `gold_memorization_check`: checks before Stage 3 whether Stage 2 accidentally memorized the RL gold set.

### `src/evodrl/pipeline.py` & `cli.py` — End-to-End Orchestration
- **`pipeline.py`** — `EvoDRLPipeline` runs Stages 1 → 2 → 3 (including optional 2-round self-ensemble) → Evaluation & Diagnostics across multiple random seeds and writes `pipeline_summary.json`.
- **`cli.py`** — Provides the `evodrl` command (`list-presets`, `test-connection`, `run-all`, `evolve`, `annotate`, `distill`, `self-ensemble`, `reinforce`, `evaluate`).

---

## 5. Plain-English Glossary

- **Teacher vs. Student**: The *Teacher* is a large, expensive LLM (e.g., 70B+ or frontier API). The *Student* is a tiny, fast SLM (e.g., 0.5B–0.8B) you actually deploy.
- **Hard Pseudo-Labels vs. Soft Targets**: A *hard pseudo-label* is a single discrete answer chosen by one teacher (e.g., "Option 3"). A *soft target* is a probability distribution over all options (e.g., `[0.05, 0.10, 0.70, 0.15]`). EvoDRL discovers that training Stage 2 on **all individual teachers' hard picks** beats small-dev calibrated soft targets!
- **Gold Isolation & The Gold-Memorization Trap**: If you show all your real labeled ("gold") examples to the student during Stage 2 SFT, it memorizes them (~90% training accuracy). When Stage 3 RL starts on those same examples, there is no reward contrast left to learn from and accuracy *drops*. Holding out half (or all) of the gold labels strictly for Stage 3 solves this.
- **Forward KL Anchor on $\mathcal{D}_U$**: A gentle tether during Stage 3 RL that penalizes the student if its predictions on unlabeled data drift too far away from the multi-teacher committee's smoothed votes $q_{\text{vote}}$. Without this tether, few-shot RL overfits the small gold set.
- **Exact-PG vs. GRPO**: Both are RL algorithms. *GRPO* samples $n$ random guesses per prompt to estimate which answers get higher reward. Because our decision task has a small discrete set of $C$ choices, *Exact-PG* computes the exact expected reward over all $C$ choices analytically — eliminating sampling noise and converging in ~18 steps.

---

## 6. Preparing Your Own Data

Save your labeled data (`labeled.jsonl`), unlabeled data (`unlabeled.jsonl`), and evaluation data (`eval.jsonl`) as JSONL files where each line is a `DecisionExample`:

```json
{
  "example_id": "ticket_0042",
  "context": "Customer reports duplicate charge on invoice #8821 after cancellation.",
  "candidates": ["Billing & Refunds", "Account Security", "Technical Bug", "Feature Request"],
  "label": 0,
  "domain": "email",
  "entity_id": "customer_991"
}
```

- Set `"label": null` (or omit `"label"`) for unlabeled rows in $\mathcal{D}_U$.
- Run the entire pipeline with one command:

```bash
evodrl run-all --config examples/free_gemini_teacher.yaml
```

### Running Distillation on Tinker (No Local GPU Required)

If you don't have a local GPU, you can run Stage 2 off-policy distillation, **On-Policy Distillation (OPD)**, or Stage 3 vote-anchored RL on Thinking Machines Lab's managed GPUs via [Tinker](https://tinker-docs.thinkingmachines.ai/cookbook/recipes/distillation/):

```bash
pip install -e ".[tinker]"
export TINKER_API_KEY="your-tinker-key"

# Option 1: EvoDRL Stage 2 Hard-Stream / Split-Gold SFT on Tinker
evodrl tinker-distill --config examples/tinker_off_policy_distillation.yaml \
  --hard-stream outputs/stage1/hard_stream.jsonl

# Option 2: Tinker Cookbook On-Policy Distillation (frozen teacher -> student)
evodrl tinker-distill --config examples/tinker_on_policy_distillation.yaml
```

---

## 7. Paper Recipe Mapping (arXiv:2612.24603)

| Paper Recipe | `stage2.mode` | `stage3.algorithm` | `stage3.anchor_type` |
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

```bibtex
@article{bian2026evodrl,
  title={EvoDRL: Evolve, Distill, and Reinforce --- From Self-Evolving LLM Portfolios to Compact Students under Sparse Feedback},
  author={Bian, Junyi and Yang, Chenghao and Wu, Haipang and Wang, Qiang and Sang, Jitao},
  journal={arXiv preprint arXiv:2612.24603},
  year={2026}
}
```
