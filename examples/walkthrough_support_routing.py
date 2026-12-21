"""Guided End-to-End Walkthrough: Distilling a Big Teacher into a Compact SLM.

Task: Customer Support Ticket Routing (4 departments):
  1. Billing & Refunds
  2. Account Security
  3. Technical Bug
  4. Feature Request

Run offline in ~10 seconds on CPU (zero API keys needed):
    python examples/walkthrough_support_routing.py

Run with a REAL FREE big teacher (e.g., Google Gemini 2.5 Flash free tier):
    export GEMINI_API_KEY="your-free-key-from-aistudio"
    python examples/walkthrough_support_routing.py --preset gemini_flash_free

Run with Groq's FREE Llama 3.3 70B teacher:
    export GROQ_API_KEY="your-free-key-from-groq"
    python examples/walkthrough_support_routing.py --preset groq_llama70b

Run with a REAL compact HuggingFace SLM (e.g., Qwen2.5-0.5B-Instruct or Qwen3.5-0.8B-Base):
    python examples/walkthrough_support_routing.py --preset gemini_flash_free --student Qwen/Qwen2.5-0.5B-Instruct
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from evodrl.core.config import (
    LLMBackendConfig,
    Stage1Config,
    Stage2Config,
    Stage3Config,
    TaskConfig,
)
from evodrl.core.formatting import AnswerOnlyFormatter
from evodrl.core.llm_backend import build_llm_backend
from evodrl.core.schema import DecisionExample
from evodrl.core.splitting import create_gold_isolation_split
from evodrl.core.tasks import build_task_adapter
from evodrl.eval.metrics import evaluate_student
from evodrl.stage1.annotate import (
    PortfolioAnnotator,
    load_hard_stream,
    load_unlabeled_supervision,
)
from evodrl.stage1.evolve import PortfolioEvolver
from evodrl.stage2.distill import Stage2Distiller
from evodrl.stage2.student import ChoiceStudentModel
from evodrl.stage3.reinforce import Stage3Reinforcer

DEPARTMENTS = [
    "Billing & Refunds",
    "Account Security",
    "Technical Bug",
    "Feature Request",
]


def build_support_datasets() -> tuple[
    list[DecisionExample],
    list[DecisionExample],
    list[DecisionExample],
    list[DecisionExample],
]:
    """Create a small, realistic support-ticket dataset (fit, dev, unlabeled, eval)."""
    templates: list[tuple[str, int, str]] = [
        # (ticket text, label index, domain/channel)
        ("My credit card was charged twice for the Pro plan invoice this month.", 0, "web"),
        ("Can I get a refund? I cancelled before renewal but still got billed.", 0, "email"),
        ("Please update our company VAT tax ID on last quarter's billing receipt.", 0, "web"),
        ("We downgraded from Enterprise to Starter, why is the invoice still $499?", 0, "email"),
        ("Someone logged into my account from an unrecognized IP address in another country.", 1, "web"),
        ("I never requested this 2FA reset code — please lock my account immediately!", 1, "mobile"),
        ("How do I rotate compromised API keys and revoke all active sessions?", 1, "web"),
        ("Suspicious password change email arrived that I did not trigger.", 1, "email"),
        ("The export CSV button throws a 500 Internal Server Error on Safari.", 2, "web"),
        ("Mobile app crashes immediately every time I upload a PDF attachment.", 2, "mobile"),
        ("Dashboard charts stay stuck on a spinning loader after yesterday's update.", 2, "web"),
        ("Webhook payloads are arriving with malformed JSON and truncated headers.", 2, "email"),
        ("Would love a dark mode toggle and keyboard shortcuts in the inbox view.", 3, "web"),
        ("Could you add Slack integration so alerts post directly to our channel?", 3, "email"),
        ("Feature idea: let admins schedule automated weekly PDF summary reports.", 3, "web"),
        ("Please support SAML group-to-role mapping for Okta workspaces.", 3, "mobile"),
    ]

    fit_ex: list[DecisionExample] = []
    dev_ex: list[DecisionExample] = []
    unlabeled_ex: list[DecisionExample] = []
    eval_ex: list[DecisionExample] = []

    for i, (text, lbl, dom) in enumerate(templates):
        # 12 fit examples (unique customer entity IDs for strict Gold Isolation)
        if i < 12:
            fit_ex.append(
                DecisionExample(
                    example_id=f"fit_{i}",
                    context=text,
                    candidates=DEPARTMENTS,
                    label=lbl,
                    domain=dom,
                    entity_id=f"customer_fit_{i}",
                )
            )
        else:
            dev_ex.append(
                DecisionExample(
                    example_id=f"dev_{i}",
                    context=text,
                    candidates=DEPARTMENTS,
                    label=lbl,
                    domain=dom,
                    entity_id=f"customer_dev_{i}",
                )
            )

        # Unlabeled pool D_U (notice label=None! In real life you have thousands of these)
        unlabeled_ex.append(
            DecisionExample(
                example_id=f"unlabeled_{i}",
                context=f"[Incoming ticket #{1000 + i}] {text}",
                candidates=DEPARTMENTS,
                label=None,
                domain=dom,
                entity_id=f"customer_u_{i}",
            )
        )

        # Held-out evaluation tickets
        eval_ex.append(
            DecisionExample(
                example_id=f"eval_{i}",
                context=f"Customer inquiry: {text}",
                candidates=DEPARTMENTS,
                label=lbl,
                domain=dom,
                entity_id=f"customer_eval_{i}",
            )
        )

    return fit_ex, dev_ex, unlabeled_ex, eval_ex


def main() -> None:
    parser = argparse.ArgumentParser(description="Guided EvoDRL support-ticket routing walkthrough.")
    parser.add_argument(
        "--preset",
        default="mock",
        help="Teacher LLM preset (mock, gemini_flash_free, groq_llama70b, openrouter_free, github_models_free, ollama_local)",
    )
    parser.add_argument(
        "--student",
        default="tiny-debug",
        help="Compact student model ('tiny-debug' for fast CPU demo, or HF model like 'Qwen/Qwen2.5-0.5B-Instruct')",
    )
    parser.add_argument("--device", default="cpu", help="Torch device (cpu, cuda, mps)")
    args = parser.parse_args()

    fit_ex, dev_ex, unlabeled_ex, eval_ex = build_support_datasets()
    task = build_task_adapter(
        TaskConfig(
            task_type="classification",
            task_name="support_ticket_routing",
            system_prompt=(
                "You are a support triage assistant. Route each customer ticket to the "
                "single best department. Respond with ONLY the option number (1-4)."
            ),
            context_label="Support Ticket",
            candidates_label="Departments",
            choice_style="numeric",
            fixed_candidates=DEPARTMENTS,
        )
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        out = Path(tmpdir)

        # =====================================================================
        # STAGE 1: EVOLVE a portfolio of big-model teachers & annotate D_U
        # =====================================================================
        print(f"\n=== STAGE 1: Evolve Teacher Portfolio (preset={args.preset}) ===")
        s1_cfg = Stage1Config(
            llm=LLMBackendConfig(preset=args.preset, max_concurrency=2),
            num_rounds=2,
            candidates_per_round=2,
            seeds=[0],
            laplace_alpha=0.5,
        )
        backend = build_llm_backend(s1_cfg.llm)
        evo_res = PortfolioEvolver(backend, task, s1_cfg).evolve(fit_ex, dev_ex)
        print(
            f"Discovered {len(evo_res.programs)} distinct teachers! "
            f"Best single dev accuracy={evo_res.oracle_metrics.best_single_macro:.2%}, "
            f"Portfolio Oracle={evo_res.oracle_metrics.oracle_macro:.2%} "
            f"(Headroom=+{evo_res.oracle_metrics.headroom_macro:.2%})."
        )

        bundle = PortfolioAnnotator(backend, task, s1_cfg).annotate(
            programs=evo_res.programs,
            unlabeled_examples=unlabeled_ex,
            demo_pool=fit_ex,
            output_dir=out / "stage1",
            dev_examples=dev_ex,
            dev_predictions=evo_res.dev_predictions,
        )
        hard_stream = load_hard_stream(bundle.hard_stream_path)
        supervision = load_unlabeled_supervision(bundle.supervision_path)
        print(
            f"Annotated {bundle.num_unlabeled} unlabeled tickets across {bundle.num_teachers} teachers "
            f"-> {bundle.num_hard_rows} hard pseudo-label rows + Laplace-smoothed vote distributions."
        )

        # =====================================================================
        # STAGE 2: DISTILL into a compact student with strict Gold Isolation
        # =====================================================================
        print(f"\n=== STAGE 2: Hard-Stream Distillation (student={args.student}) ===")
        gold_split = create_gold_isolation_split(fit_ex, mode="split_gold", sft_fraction=0.5, seed=0)
        print(
            f"Gold Isolation: {len(gold_split.sft_gold)} gold rows for SFT, "
            f"{len(gold_split.rl_gold)} unseen gold rows reserved for Stage 3 RL "
            f"(entity overlap = {len(gold_split.entity_overlap)})."
        )

        student = ChoiceStudentModel.from_pretrained(args.student, device=args.device, bf16=False)
        s2_cfg = Stage2Config(
            model_name_or_path=args.student,
            mode="split_gold",
            steps=10 if args.student == "tiny-debug" else 30,
            batch_size=8,
            gold_rows_per_step=2,
            pseudo_rows_per_step=6,
            learning_rate=5e-3 if args.student == "tiny-debug" else 1e-5,
            bf16=False,
        )
        s2_res = Stage2Distiller(student, task, s2_cfg).train(
            output_dir=out / "stage2",
            seed=0,
            sft_gold=gold_split.sft_gold,
            unlabeled_examples=unlabeled_ex,
            hard_stream=hard_stream,
        )
        s2_eval = evaluate_student(student, eval_ex, task, batch_size=8)
        print(
            f"Stage 2 complete ({s2_res.steps_completed} steps, final_loss={s2_res.final_loss:.4f}) "
            f"-> Eval Macro Hit@1 = {s2_eval.macro_hit1:.2%}"
        )

        # =====================================================================
        # STAGE 3: REINFORCE on held-out gold, anchored by teacher votes on D_U
        # =====================================================================
        print("\n=== STAGE 3: Teacher-Anchored Few-Shot RL (Exact-PG + Vote-KL) ===")
        s3_cfg = Stage3Config(
            algorithm="exact_pg",
            anchor_type="smoothed_votes",
            anchor_kl_weight=0.5,
            ref_kl_weight=1e-3,
            learning_rate=1e-3 if args.student == "tiny-debug" else 2e-6,
            prompt_batch_size=6,
            mini_batch_size=3,
            unlabeled_batch_size=6,
            max_steps=4,
            bf16=False,
        )
        s3_res = Stage3Reinforcer(student, task, s3_cfg).train(
            rl_gold=gold_split.rl_gold,
            unlabeled_examples=unlabeled_ex,
            supervision_map=supervision,
            output_dir=out / "stage3",
            seed=0,
        )
        s3_eval = evaluate_student(student, eval_ex, task, batch_size=8)
        print(
            f"Stage 3 complete ({s3_res.steps_completed} steps, "
            f"step-1 reward={s3_res.first_step_reward:.3f}) "
            f"-> Eval Macro Hit@1 = {s3_eval.macro_hit1:.2%}"
        )

        # =====================================================================
        # INFERENCE: Use the trained compact student on a brand-new ticket!
        # =====================================================================
        print("\n=== LIVE INFERENCE ON A BRAND-NEW TICKET ===")
        new_ticket = DecisionExample(
            example_id="live_001",
            context="My card was billed twice after I cancelled my subscription yesterday.",
            candidates=DEPARTMENTS,
            domain="web",
        )
        formatter = AnswerOnlyFormatter(task=task, tokenizer=student.tokenizer)
        probs = student.predict_probabilities([new_ticket], formatter, batch_size=1)[0]
        best_idx = max(range(len(probs)), key=lambda i: probs[i])
        print(f"Ticket: \"{new_ticket.context}\"")
        for dept, p in zip(DEPARTMENTS, probs):
            marker = " <-- PREDICTED" if dept == DEPARTMENTS[best_idx] else ""
            print(f"  {dept:<22s}: {p:6.2%}{marker}")


if __name__ == "__main__":
    main()
