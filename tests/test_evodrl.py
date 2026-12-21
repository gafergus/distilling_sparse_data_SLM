"""Comprehensive test suite for EvoDRL (distilling_sparse_data_SLM)."""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest

from evodrl.core.config import (
    EvalConfig,
    EvoDRLConfig,
    LLMBackendConfig,
    Stage1Config,
    Stage2Config,
    Stage3Config,
    TaskConfig,
    TinkerConfig,
)
from evodrl.core.llm_backend import MockLLMBackend
from evodrl.core.schema import (
    DecisionExample,
    compute_laplace_smoothed_votes,
    permute_distribution,
    unpermute_distribution,
)
from evodrl.core.splitting import (
    DataSanitizer,
    create_gold_isolation_split,
    deduplicate_eval_by_entity,
)
from evodrl.core.tasks import build_task_adapter
from evodrl.eval.diagnostics import gold_memorization_check
from evodrl.pipeline import EvoDRLPipeline
from evodrl.stage1.annotate import (
    PortfolioAnnotator,
    load_hard_stream,
    load_unlabeled_supervision,
)
from evodrl.stage1.evolve import PortfolioEvolver
from evodrl.stage1.program import DecisionProgram
from evodrl.stage2.distill import Stage2Distiller
from evodrl.stage2.student import ChoiceStudentModel
from evodrl.stage2.tinker_distill import MockTinkerServiceClient, TinkerDistiller
from evodrl.stage3.anchors import build_self_ensemble_supervision
from evodrl.stage3.reinforce import Stage3Reinforcer


def _make_examples(n: int, seed_tag: str = "x", labeled: bool = True, num_c: int = 4) -> list[DecisionExample]:
    domains = ["dom_a", "dom_b", "dom_c"]
    cands = [f"Option {i} keyword_{i}" for i in range(num_c)]
    out: list[DecisionExample] = []
    for i in range(n):
        lbl = i % num_c
        out.append(
            DecisionExample(
                example_id=f"{seed_tag}_{i}",
                context=f"Context {i} strongly mentions keyword_{lbl} in {domains[i % 3]}.",
                candidates=cands,
                label=lbl if labeled else None,
                domain=domains[i % 3],
                entity_id=f"ent_{seed_tag}_{i // 2}",
            )
        )
    return out


def test_candidate_permutation_bijection_and_laplace_smoothing() -> None:
    ex = DecisionExample(
        example_id="e1",
        context="sample context",
        candidates=["A", "B", "C", "D", "E"],
        label=2,
        rewards=[0.0, 0.2, 1.0, 0.1, 0.0],
    )
    perm = [3, 0, 4, 2, 1]
    ex_p, got_perm = ex.permute_candidates(perm)
    assert got_perm == perm
    assert ex_p.candidates[ex_p.label] == "C"  # type: ignore[index]
    assert ex_p.rewards[ex_p.label] == 1.0  # type: ignore[index]

    votes = [10, 0, 5, 2, 5]
    q = compute_laplace_smoothed_votes(votes, alpha=0.5)
    assert pytest.approx(sum(q), abs=1e-9) == 1.0
    assert all(p > 0.0 for p in q)  # Laplace prevents zero-probability collapse

    q_perm = permute_distribution(q, perm)
    q_back = unpermute_distribution(q_perm, perm)
    assert pytest.approx(q_back, abs=1e-9) == q


def test_entity_disjoint_gold_isolation_and_dedup() -> None:
    fit_ex = _make_examples(40, seed_tag="fit", labeled=True)

    # Pure-Pseudo reserves all gold for Stage 3
    pp = create_gold_isolation_split(fit_ex, mode="pure_pseudo")
    assert len(pp.sft_gold) == 0
    assert len(pp.rl_gold) == 40

    # Split-Gold enforces ZERO entity overlap
    sg = create_gold_isolation_split(fit_ex, mode="split_gold", sft_fraction=0.5, seed=0)
    assert len(sg.sft_gold) > 0 and len(sg.rl_gold) > 0
    assert len(sg.sft_gold) + len(sg.rl_gold) == 40
    assert len(sg.entity_overlap) == 0

    # Dedup eval removes overlapping entity_ids
    eval_ex = [fit_ex[0].model_copy(update={"example_id": "ev_overlap"})] + _make_examples(
        6, seed_tag="ev_fresh", labeled=True
    )
    deduped = deduplicate_eval_by_entity(eval_ex, fit_ex)
    assert len(deduped) == 6

    # DataSanitizer filters empty / duplicate / noisy examples
    sanitizer = DataSanitizer(min_context_chars=5, max_template_markers=1)
    dirty = [
        fit_ex[0],
        fit_ex[0],  # duplicate
        fit_ex[1].model_copy(update={"context": "hi"}),  # too short
        fit_ex[2].model_copy(update={"context": "{{a}} {{b}} noisy template"}),
    ]
    cleaned = sanitizer.clean(dirty)
    assert len(cleaned) == 1


def test_normalized_program_hash_and_truncation_retry() -> None:
    p1 = DecisionProgram(system_prompt="Be   helpful.\nAlways pick one.")
    p2 = DecisionProgram(system_prompt="Be helpful. Always pick one.")
    assert p1.normalized_hash() == p2.normalized_hash()
    assert len(p1.normalized_hash()) == 16

    # Truncation-consistent retry (4096 -> 16384)
    backend = MockLLMBackend(
        LLMBackendConfig(provider="mock", initial_max_tokens=4096, retry_max_tokens=16384),
        seed=0,
        simulate_truncation_rate=1.0,
    )
    resp = backend.complete([{"role": "user", "content": "1. Alpha\n2. Beta"}], enable_truncation_retry=True)
    assert resp.retried_extended is True
    assert resp.finish_reason == "stop"


def test_stage1_evolve_and_annotate(tmp_path: Path) -> None:
    fit_ex = _make_examples(12, seed_tag="fit", labeled=True)
    dev_ex = _make_examples(8, seed_tag="dev", labeled=True)
    u_ex = _make_examples(10, seed_tag="u", labeled=False)

    task = build_task_adapter(TaskConfig(task_type="generic", choice_style="numeric"))
    s1_cfg = Stage1Config(
        llm=LLMBackendConfig(provider="mock", max_concurrency=1),
        num_rounds=2,
        candidates_per_round=2,
        seeds=[0],
        laplace_alpha=0.5,
    )
    backend = MockLLMBackend(s1_cfg.llm, seed=0)

    evolver = PortfolioEvolver(backend, task, s1_cfg)
    evo_res = evolver.evolve(fit_ex, dev_ex)
    assert len(evo_res.programs) >= 2
    assert evo_res.oracle_metrics.oracle_macro >= evo_res.oracle_metrics.best_single_macro
    assert evo_res.oracle_metrics.headroom_macro >= 0.0

    # Strict hash deduplication check
    hashes = [p.normalized_hash() for p in evo_res.programs]
    assert len(hashes) == len(set(hashes))

    annotator = PortfolioAnnotator(backend, task, s1_cfg)
    bundle = annotator.annotate(
        programs=evo_res.programs,
        unlabeled_examples=u_ex,
        demo_pool=fit_ex,
        output_dir=tmp_path / "s1",
        dev_examples=dev_ex,
        dev_predictions=evo_res.dev_predictions,
    )
    assert bundle.num_teachers == len(evo_res.programs)
    assert bundle.num_hard_rows == len(evo_res.programs) * len(u_ex)

    hard = load_hard_stream(bundle.hard_stream_path)
    sup = load_unlabeled_supervision(bundle.supervision_path)
    assert len(hard) == bundle.num_hard_rows
    assert len(sup) == len(u_ex)
    assert sup[u_ex[0].example_id].calibrated_soft is not None


def test_stage2_modes_and_latent_routing_ablation(tmp_path: Path) -> None:
    fit_ex = _make_examples(12, seed_tag="fit", labeled=True)
    u_ex = _make_examples(12, seed_tag="u", labeled=False)
    task = build_task_adapter(TaskConfig(task_type="generic"))

    s1_cfg = Stage1Config(llm=LLMBackendConfig(provider="mock", max_concurrency=1), num_rounds=1, candidates_per_round=2, seeds=[0])
    backend = MockLLMBackend(s1_cfg.llm, seed=0)
    evo_res = PortfolioEvolver(backend, task, s1_cfg).evolve(fit_ex, fit_ex[:4])
    bundle = PortfolioAnnotator(backend, task, s1_cfg).annotate(
        evo_res.programs, u_ex, fit_ex, tmp_path / "s1", dev_examples=fit_ex[:4], dev_predictions=evo_res.dev_predictions
    )
    hard = load_hard_stream(bundle.hard_stream_path)
    sup = load_unlabeled_supervision(bundle.supervision_path)

    # Test pure_pseudo, split_gold, soft_kd, and latent routing ablation
    for mode, routing in [("pure_pseudo", False), ("split_gold", False), ("soft_kd", False), ("pure_pseudo", True)]:
        student = ChoiceStudentModel.from_pretrained(
            "tiny-debug", device="cpu", bf16=False, enable_latent_routing=routing
        )
        cfg = Stage2Config(
            model_name_or_path="tiny-debug",
            mode=mode,  # type: ignore[arg-type]
            steps=3,
            batch_size=4,
            gold_rows_per_step=2,
            pseudo_rows_per_step=2,
            learning_rate=1e-3,
            bf16=False,
            enable_latent_routing=routing,
        )
        res = Stage2Distiller(student, task, cfg).train(
            output_dir=tmp_path / f"s2_{mode}_{routing}",
            seed=0,
            sft_gold=fit_ex[:6],
            unlabeled_examples=u_ex,
            hard_stream=hard,
            supervision_map=sup,
        )
        assert res.steps_completed == 3
        assert Path(res.checkpoint_dir).exists()


def test_stage3_exact_pg_grpo_self_ensemble_and_memorization_warning(tmp_path: Path) -> None:
    rl_gold = _make_examples(12, seed_tag="rl", labeled=True)
    u_ex = _make_examples(12, seed_tag="u", labeled=False)
    task = build_task_adapter(TaskConfig(task_type="generic"))

    s1_cfg = Stage1Config(llm=LLMBackendConfig(provider="mock", max_concurrency=1), num_rounds=1, candidates_per_round=1, seeds=[0])
    backend = MockLLMBackend(s1_cfg.llm, seed=0)
    evo_res = PortfolioEvolver(backend, task, s1_cfg).evolve(rl_gold, rl_gold[:4])
    bundle = PortfolioAnnotator(backend, task, s1_cfg).annotate(
        evo_res.programs, u_ex, rl_gold, tmp_path / "s1"
    )
    sup = load_unlabeled_supervision(bundle.supervision_path)

    base_student = ChoiceStudentModel.from_pretrained("tiny-debug", device="cpu", bf16=False)
    base_ckpt = base_student.save_pretrained(tmp_path / "base_s2")

    # 1. Exact-PG + Vote-KL
    s_epg = ChoiceStudentModel.from_pretrained(base_ckpt, device="cpu", bf16=False)
    epg_cfg = Stage3Config(
        algorithm="exact_pg",
        anchor_type="smoothed_votes",
        anchor_kl_weight=0.5,
        prompt_batch_size=4,
        mini_batch_size=2,
        unlabeled_batch_size=4,
        max_steps=3,
        bf16=False,
    )
    res_epg = Stage3Reinforcer(s_epg, task, epg_cfg).train(
        rl_gold, u_ex, sup, tmp_path / "s3_epg", seed=0
    )
    assert res_epg.steps_completed == 3

    # 2. GRPO + Self-Ensemble mixing
    mixed_sup = build_self_ensemble_supervision(
        checkpoint_dirs=[res_epg.checkpoint_dir],
        unlabeled_examples=u_ex,
        base_supervision=sup,
        task=task,
        mix_weight=0.5,
        device="cpu",
        output_path=tmp_path / "self_ens.jsonl",
    )
    assert mixed_sup[u_ex[0].example_id].mixed_soft is not None

    s_grpo = ChoiceStudentModel.from_pretrained(base_ckpt, device="cpu", bf16=False)
    grpo_cfg = Stage3Config(
        algorithm="grpo",
        anchor_type="self_ensemble_mix",
        anchor_kl_weight=0.5,
        prompt_batch_size=4,
        mini_batch_size=2,
        unlabeled_batch_size=4,
        grpo_num_rollouts=4,
        max_steps=3,
        bf16=False,
        ema_decay=0.95,
    )
    res_grpo = Stage3Reinforcer(s_grpo, task, grpo_cfg).train(
        rl_gold, u_ex, mixed_sup, tmp_path / "s3_grpo", seed=0
    )
    assert res_grpo.steps_completed == 3

    # 3. Gold-Memorization Trap warning triggers when threshold is exceeded
    s_warn = ChoiceStudentModel.from_pretrained(base_ckpt, device="cpu", bf16=False)
    warn_cfg = Stage3Config(
        algorithm="exact_pg",
        anchor_type="smoothed_votes",
        prompt_batch_size=4,
        mini_batch_size=4,
        unlabeled_batch_size=4,
        max_steps=1,
        bf16=False,
        gold_memorization_warn_threshold=0.0,  # force trigger
    )
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res_warn = Stage3Reinforcer(s_warn, task, warn_cfg).train(
            rl_gold, u_ex, sup, tmp_path / "s3_warn", seed=0
        )
        assert res_warn.gold_memorization_warning is True
        assert any("Gold-Memorization Trap" in str(x.message) for x in w)


def test_evaluation_tta_bootstrap_and_end_to_end_pipeline(tmp_path: Path) -> None:
    fit_ex = _make_examples(16, seed_tag="fit", labeled=True)
    dev_ex = _make_examples(8, seed_tag="dev", labeled=True)
    u_ex = _make_examples(16, seed_tag="u", labeled=False)
    eval_ex = _make_examples(12, seed_tag="ev", labeled=True)

    cfg = EvoDRLConfig(
        experiment_name="test_e2e",
        output_dir=str(tmp_path / "e2e"),
        task=TaskConfig(task_type="classification", task_name="test_cls"),
        stage1=Stage1Config(
            llm=LLMBackendConfig(provider="mock", max_concurrency=1),
            num_rounds=1,
            candidates_per_round=2,
            seeds=[0],
        ),
        stage2=Stage2Config(
            model_name_or_path="tiny-debug",
            mode="pure_pseudo",
            steps=4,
            batch_size=4,
            learning_rate=1e-3,
            bf16=False,
            seeds=[0, 1],
        ),
        stage3=Stage3Config(
            algorithm="grpo",
            anchor_type="self_ensemble_mix",
            anchor_kl_weight=0.5,
            prompt_batch_size=4,
            mini_batch_size=2,
            unlabeled_batch_size=4,
            grpo_num_rollouts=4,
            max_steps=2,
            bf16=False,
        ),
        eval=EvalConfig(
            batch_size=4,
            tta_permutations=3,
            bootstrap_resamples=200,
            run_dedup_eval=True,
            run_candidate_only_diagnostic=True,
        ),
    )

    pipeline = EvoDRLPipeline(cfg, llm_backend=MockLLMBackend(seed=0), device="cpu")
    summary = pipeline.run(fit_ex, dev_ex, u_ex, eval_ex)

    assert summary.num_teachers >= 2
    assert len(summary.stage2_checkpoints) == 2
    assert len(summary.stage3_checkpoints) == 2
    assert summary.stage3_vs_stage2_bootstrap is not None
    assert summary.candidate_shortcut_report is not None
    assert (tmp_path / "e2e" / "pipeline_summary.json").exists()

    # Check gold_memorization_check helper directly
    s2 = ChoiceStudentModel.from_pretrained(summary.stage2_checkpoints[0], device="cpu", bf16=False)
    mem_rep = gold_memorization_check(s2, fit_ex, build_task_adapter(cfg.task), batch_size=4)
    assert 0.0 <= mem_rep.rl_gold_micro_hit1 <= 1.0


def test_free_model_presets_and_overrides() -> None:
    groq_cfg = LLMBackendConfig(preset="groq_llama70b")
    assert groq_cfg.provider == "openai_compatible"
    assert groq_cfg.api_base == "https://api.groq.com/openai/v1"
    assert groq_cfg.api_key_env == "GROQ_API_KEY"
    assert "70b" in groq_cfg.model.lower()

    gemini_cfg = LLMBackendConfig(preset="gemini_flash_free", model="gemini-2.5-pro")
    assert gemini_cfg.provider == "gemini"
    assert gemini_cfg.api_key_env == "GEMINI_API_KEY"
    assert gemini_cfg.model == "gemini-2.5-pro"  # explicit override preserved

    ollama_cfg = LLMBackendConfig(preset="ollama_local")
    assert ollama_cfg.api_base == "http://localhost:11434/v1"

    with pytest.raises(ValueError, match="Unknown model preset"):
        LLMBackendConfig(preset="nonexistent_preset")


def test_tinker_off_policy_on_policy_and_stage3_rl(tmp_path: Path) -> None:
    fit_ex = _make_examples(12, seed_tag="tk_fit", labeled=True)
    u_ex = _make_examples(12, seed_tag="tk_u", labeled=False)
    task = build_task_adapter(TaskConfig(task_type="generic"))

    s1_cfg = Stage1Config(
        llm=LLMBackendConfig(preset="mock", max_concurrency=1),
        num_rounds=1,
        candidates_per_round=1,
        seeds=[0],
    )
    backend = MockLLMBackend(s1_cfg.llm, seed=0)
    evo_res = PortfolioEvolver(backend, task, s1_cfg).evolve(fit_ex, fit_ex[:4])
    bundle = PortfolioAnnotator(backend, task, s1_cfg).annotate(
        evo_res.programs,
        u_ex,
        fit_ex,
        tmp_path / "s1",
        dev_examples=fit_ex[:4],
        dev_predictions=evo_res.dev_predictions,
    )
    hard = load_hard_stream(bundle.hard_stream_path)
    sup = load_unlabeled_supervision(bundle.supervision_path)

    mock_service = MockTinkerServiceClient()
    tk_cfg = TinkerConfig(
        enabled=True,
        base_model="Qwen/Qwen3.5-4B",
        teacher_model="Qwen/Qwen3.5-9B",
        lora_rank=16,
        opd_steps=3,
        use_mock=True,
    )
    distiller = TinkerDistiller(task=task, tinker_config=tk_cfg, service_client=mock_service)

    # 1. Off-policy Stage 2 (split_gold + soft_kd)
    s2_split = distiller.run_off_policy_stage2(
        Stage2Config(mode="split_gold", steps=3, batch_size=4, gold_rows_per_step=2, pseudo_rows_per_step=2),
        sft_gold=fit_ex[:6],
        unlabeled_examples=u_ex,
        hard_stream=hard,
        output_dir=tmp_path / "tk_s2_split",
    )
    assert s2_split.steps_completed == 3
    assert s2_split.checkpoint_uri.startswith("tinker://")

    s2_soft = distiller.run_off_policy_stage2(
        Stage2Config(mode="soft_kd", steps=2, batch_size=4),
        unlabeled_examples=u_ex,
        supervision_map=sup,
        output_dir=tmp_path / "tk_s2_soft",
    )
    assert s2_soft.steps_completed == 2

    # 2. Tinker Cookbook On-Policy Distillation (OPD)
    opd_res = distiller.run_on_policy_distillation(
        unlabeled_examples=u_ex,
        steps=3,
        batch_size=4,
        learning_rate=1e-4,
        output_dir=tmp_path / "tk_opd",
    )
    assert opd_res.steps_completed == 3
    assert opd_res.teacher_model == "Qwen/Qwen3.5-9B"

    # 3. Stage 3 Vote-Anchored RL on Tinker (Exact-PG + GRPO)
    rl_exact = distiller.run_stage3_anchored_rl(
        Stage3Config(algorithm="exact_pg", prompt_batch_size=4, unlabeled_batch_size=4, max_steps=2),
        rl_gold=fit_ex[6:],
        unlabeled_examples=u_ex,
        supervision_map=sup,
        output_dir=tmp_path / "tk_s3_exact",
    )
    assert rl_exact.steps_completed == 2

    rl_grpo = distiller.run_stage3_anchored_rl(
        Stage3Config(algorithm="grpo", grpo_num_rollouts=4, prompt_batch_size=4, unlabeled_batch_size=4, max_steps=2),
        rl_gold=fit_ex[6:],
        unlabeled_examples=u_ex,
        supervision_map=sup,
        output_dir=tmp_path / "tk_s3_grpo",
    )
    assert rl_grpo.steps_completed == 2
    assert len(mock_service.created_training_clients) == 5
