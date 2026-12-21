"""Command-line interface for EvoDRL (distilling_sparse_data_SLM)."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from evodrl.core.config import EvoDRLConfig, LLMBackendConfig
from evodrl.core.llm_backend import build_llm_backend
from evodrl.core.presets import format_presets_table
from evodrl.core.schema import load_examples_jsonl
from evodrl.core.splitting import create_gold_isolation_split, split_labeled_data
from evodrl.core.tasks import build_task_adapter
from evodrl.eval.metrics import evaluate_student
from evodrl.pipeline import EvoDRLPipeline
from evodrl.stage1.annotate import (
    PortfolioAnnotator,
    load_hard_stream,
    load_unlabeled_supervision,
)
from evodrl.stage1.evolve import EvolutionResult, PortfolioEvolver
from evodrl.stage2.distill import Stage2Distiller
from evodrl.stage2.student import ChoiceStudentModel
from evodrl.stage2.tinker_distill import TinkerDistiller
from evodrl.stage3.anchors import build_self_ensemble_supervision
from evodrl.stage3.reinforce import Stage3Reinforcer


def _load_fit_dev(cfg: EvoDRLConfig):
    if cfg.labeled_fit_path and cfg.labeled_dev_path:
        return load_examples_jsonl(cfg.labeled_fit_path), load_examples_jsonl(cfg.labeled_dev_path)
    if cfg.labeled_all_path:
        all_ex = load_examples_jsonl(cfg.labeled_all_path)
        return split_labeled_data(
            all_ex, dev_fraction=cfg.dev_fraction, seed=cfg.stage2.split_seed, entity_disjoint=True
        )
    raise ValueError("Config must specify labeled_fit_path+labeled_dev_path or labeled_all_path")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="evodrl",
        description="EvoDRL: Evolve-Distill-Reinforce general-purpose compact SLM framework.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # run-all
    p_all = sub.add_parser("run-all", help="Run full Stage 1 -> Stage 2 -> Stage 3 -> Eval pipeline")
    p_all.add_argument("--config", required=True, help="Path to EvoDRL YAML config")
    p_all.add_argument("--device", default=None, help="Override torch device (cuda/mps/cpu)")

    # evolve
    p_evo = sub.add_parser("evolve", help="Stage 1: Evolve black-box teacher portfolio")
    p_evo.add_argument("--config", required=True)

    # annotate
    p_ann = sub.add_parser("annotate", help="Stage 1: Uniformly annotate D_U with portfolio")
    p_ann.add_argument("--config", required=True)
    p_ann.add_argument("--portfolio", required=True, help="Path to portfolio.json")

    # distill
    p_dis = sub.add_parser("distill", help="Stage 2: Hard-stream multi-teacher distillation")
    p_dis.add_argument("--config", required=True)
    p_dis.add_argument("--hard-stream", required=True)
    p_dis.add_argument("--supervision", default=None)
    p_dis.add_argument("--seed", type=int, default=0)
    p_dis.add_argument("--device", default=None)

    # self-ensemble
    p_se = sub.add_parser("self-ensemble", help="Build blind D_U self-ensemble + vote anchor")
    p_se.add_argument("--config", required=True)
    p_se.add_argument("--checkpoints", nargs="+", required=True)
    p_se.add_argument("--base-supervision", required=True)
    p_se.add_argument("--output", required=True)
    p_se.add_argument("--device", default=None)

    # reinforce
    p_rl = sub.add_parser("reinforce", help="Stage 3: Teacher-anchored few-shot RL")
    p_rl.add_argument("--config", required=True)
    p_rl.add_argument("--stage2-checkpoint", required=True)
    p_rl.add_argument("--supervision", required=True)
    p_rl.add_argument("--seed", type=int, default=0)
    p_rl.add_argument("--device", default=None)

    # list-presets
    sub.add_parser("list-presets", help="List built-in FREE big-model presets for Stage 1 testing")

    # test-connection
    p_tc = sub.add_parser("test-connection", help="Send a quick test prompt to a teacher preset")
    p_tc.add_argument("--preset", required=True, help="Preset name (run `evodrl list-presets`)")
    p_tc.add_argument("--model", default=None, help="Optional model override")

    # tinker-distill
    p_tk = sub.add_parser(
        "tinker-distill",
        help="Run Stage 2 off-policy, On-Policy Distillation (OPD), or Stage 3 RL on Tinker managed GPUs",
    )
    p_tk.add_argument("--config", required=True)
    p_tk.add_argument("--hard-stream", default=None, help="Path to Stage 1 hard_stream.jsonl (off_policy_sft)")
    p_tk.add_argument("--supervision", default=None, help="Path to unlabeled_supervision.jsonl (soft_kd / stage3_rl)")
    p_tk.add_argument("--seed", type=int, default=0)

    # evaluate
    p_ev = sub.add_parser("evaluate", help="Evaluate a student checkpoint on labeled eval set")
    p_ev.add_argument("--config", required=True)
    p_ev.add_argument("--checkpoint", required=True)
    p_ev.add_argument("--device", default=None)

    args = parser.parse_args(argv)

    if args.command == "list-presets":
        print(format_presets_table())
        return 0

    if args.command == "test-connection":
        llm_kwargs = {"preset": args.preset}
        if args.model:
            llm_kwargs["model"] = args.model
        llm_cfg = LLMBackendConfig(**llm_kwargs)
        backend = build_llm_backend(llm_cfg)
        resp = backend.complete(
            [
                {"role": "system", "content": "Respond with ONLY the number of the best option."},
                {
                    "role": "user",
                    "content": "Ticket: I was double-charged on my invoice.\n1. Billing\n2. Security\n3. Bug",
                },
            ],
            temperature=0.0,
            max_tokens=64,
        )
        print(
            json.dumps(
                {
                    "preset": args.preset,
                    "provider": llm_cfg.provider,
                    "model": llm_cfg.model,
                    "api_base": llm_cfg.api_base,
                    "response_text": resp.text.strip(),
                    "finish_reason": resp.finish_reason,
                },
                indent=2,
            )
        )
        return 0

    cfg = EvoDRLConfig.from_yaml(args.config)
    task = build_task_adapter(cfg.task)
    out_dir = Path(cfg.output_dir)

    if args.command == "run-all":
        pipeline = EvoDRLPipeline(cfg, device=args.device)
        summary = pipeline.run()
        print(summary.model_dump_json(indent=2))
        return 0

    if args.command == "evolve":
        fit_ex, dev_ex = _load_fit_dev(cfg)
        backend = build_llm_backend(cfg.stage1.llm)
        res = PortfolioEvolver(backend, task, cfg.stage1).evolve(fit_ex, dev_ex)
        path = res.save(out_dir / "stage1")
        print(json.dumps({"portfolio_path": str(path), "oracle_metrics": res.oracle_metrics.model_dump()}, indent=2))
        return 0

    if args.command == "annotate":
        fit_ex, dev_ex = _load_fit_dev(cfg)
        unlabeled_ex = load_examples_jsonl(cfg.unlabeled_path)  # type: ignore[arg-type]
        evo_res = EvolutionResult.load(args.portfolio)
        backend = build_llm_backend(cfg.stage1.llm)
        bundle = PortfolioAnnotator(backend, task, cfg.stage1).annotate(
            programs=evo_res.programs,
            unlabeled_examples=unlabeled_ex,
            demo_pool=fit_ex,
            output_dir=out_dir / "stage1",
            dev_examples=dev_ex,
            dev_predictions=evo_res.dev_predictions,
        )
        print(bundle.model_dump_json(indent=2))
        return 0

    if args.command == "distill":
        fit_ex, _ = _load_fit_dev(cfg)
        unlabeled_ex = load_examples_jsonl(cfg.unlabeled_path)  # type: ignore[arg-type]
        gold_split = create_gold_isolation_split(
            fit_ex, mode=cfg.stage2.mode, sft_fraction=cfg.stage2.sft_gold_fraction, seed=cfg.stage2.split_seed
        )
        hard_stream = load_hard_stream(args.hard_stream)
        sup_map = load_unlabeled_supervision(args.supervision) if args.supervision else None
        student = ChoiceStudentModel.from_pretrained(
            cfg.stage2.model_name_or_path, device=args.device, bf16=cfg.stage2.bf16
        )
        res = Stage2Distiller(student, task, cfg.stage2).train(
            output_dir=out_dir / "stage2" / f"seed_{args.seed}",
            seed=args.seed,
            sft_gold=gold_split.sft_gold,
            unlabeled_examples=unlabeled_ex,
            hard_stream=hard_stream,
            supervision_map=sup_map,
        )
        print(res.model_dump_json(indent=2))
        return 0

    if args.command == "self-ensemble":
        unlabeled_ex = load_examples_jsonl(cfg.unlabeled_path)  # type: ignore[arg-type]
        base_sup = load_unlabeled_supervision(args.base_supervision)
        build_self_ensemble_supervision(
            checkpoint_dirs=args.checkpoints,
            unlabeled_examples=unlabeled_ex,
            base_supervision=base_sup,
            task=task,
            mix_weight=cfg.stage3.self_ensemble_mix_weight,
            batch_size=cfg.eval.batch_size,
            max_seq_len=cfg.stage2.max_seq_len,
            device=args.device,
            output_path=args.output,
        )
        print(json.dumps({"self_ensemble_supervision": args.output}, indent=2))
        return 0

    if args.command == "reinforce":
        fit_ex, _ = _load_fit_dev(cfg)
        unlabeled_ex = load_examples_jsonl(cfg.unlabeled_path)  # type: ignore[arg-type]
        gold_split = create_gold_isolation_split(
            fit_ex, mode=cfg.stage2.mode, sft_fraction=cfg.stage2.sft_gold_fraction, seed=cfg.stage2.split_seed
        )
        sup_map = load_unlabeled_supervision(args.supervision)
        student = ChoiceStudentModel.from_pretrained(
            args.stage2_checkpoint, device=args.device, bf16=cfg.stage3.bf16
        )
        res = Stage3Reinforcer(
            student, task, cfg.stage3, max_seq_len=cfg.stage2.max_seq_len
        ).train(
            rl_gold=gold_split.rl_gold,
            unlabeled_examples=unlabeled_ex,
            supervision_map=sup_map,
            output_dir=out_dir / "stage3" / f"seed_{args.seed}",
            seed=args.seed,
        )
        print(res.model_dump_json(indent=2))
        return 0

    if args.command == "tinker-distill":
        unlabeled_ex = load_examples_jsonl(cfg.unlabeled_path)  # type: ignore[arg-type]
        distiller = TinkerDistiller(task=task, tinker_config=cfg.tinker)
        mode = cfg.tinker.mode

        if mode == "off_policy_sft":
            fit_ex, _ = _load_fit_dev(cfg)
            gold_split = create_gold_isolation_split(
                fit_ex,
                mode=cfg.stage2.mode,
                sft_fraction=cfg.stage2.sft_gold_fraction,
                seed=cfg.stage2.split_seed,
            )
            hard_stream = load_hard_stream(args.hard_stream) if args.hard_stream else None
            sup_map = load_unlabeled_supervision(args.supervision) if args.supervision else None
            res = distiller.run_off_policy_stage2(
                stage2_config=cfg.stage2,
                sft_gold=gold_split.sft_gold,
                unlabeled_examples=unlabeled_ex,
                hard_stream=hard_stream,
                supervision_map=sup_map,
                seed=args.seed,
                output_dir=out_dir / "tinker_stage2" / f"seed_{args.seed}",
            )
        elif mode == "on_policy_distillation":
            res = distiller.run_on_policy_distillation(
                unlabeled_examples=unlabeled_ex,
                steps=cfg.tinker.opd_steps,
                batch_size=cfg.stage2.batch_size,
                learning_rate=cfg.stage2.learning_rate,
                kl_coef=cfg.tinker.opd_kl_coef,
                seed=args.seed,
                output_dir=out_dir / "tinker_opd" / f"seed_{args.seed}",
            )
        elif mode == "stage3_rl":
            fit_ex, _ = _load_fit_dev(cfg)
            gold_split = create_gold_isolation_split(
                fit_ex,
                mode=cfg.stage2.mode,
                sft_fraction=cfg.stage2.sft_gold_fraction,
                seed=cfg.stage2.split_seed,
            )
            if not args.supervision:
                raise ValueError("--supervision is required for tinker.mode=stage3_rl")
            sup_map = load_unlabeled_supervision(args.supervision)
            res = distiller.run_stage3_anchored_rl(
                stage3_config=cfg.stage3,
                rl_gold=gold_split.rl_gold,
                unlabeled_examples=unlabeled_ex,
                supervision_map=sup_map,
                seed=args.seed,
                output_dir=out_dir / "tinker_stage3" / f"seed_{args.seed}",
            )
        else:
            raise ValueError(f"Unknown tinker.mode: {mode}")

        print(res.model_dump_json(indent=2))
        return 0

    if args.command == "evaluate":
        eval_ex = load_examples_jsonl(cfg.eval_path)  # type: ignore[arg-type]
        fit_ex, _ = _load_fit_dev(cfg)
        student = ChoiceStudentModel.from_pretrained(args.checkpoint, device=args.device)
        res = evaluate_student(
            student,
            eval_ex,
            task,
            batch_size=cfg.eval.batch_size,
            max_seq_len=cfg.stage2.max_seq_len,
            tta_permutations=cfg.eval.tta_permutations,
            train_examples_for_dedup=fit_ex if cfg.eval.run_dedup_eval else None,
        )
        print(res.model_dump_json(indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
