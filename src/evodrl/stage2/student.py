"""Compact Student LM wrapper supporting HuggingFace CausalLMs and a lightweight TinyCausalLM.

Handles:
  - Answer-only cross-entropy loss (supervising choice digit + EOS token only)
  - Exact C-choice logit extraction at the final prompt token position
  - Soft-target forward KL distillation loss
  - Optional Explicit Latent Strategy Routing with MI regularization (RQ3 ablation)
  - Clean save/load in native HF format (Appendix C fix #1)
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from evodrl.core.formatting import (
    AnswerOnlyFormatter,
    EncodedChoicePrompt,
    ensure_eos_and_pad_tokens,
)


class SimpleCharTokenizer:
    """Zero-dependency byte/ASCII tokenizer for CPU tests and synthetic quickstart demos."""

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {
            "<|pad|>": 0,
            "<|im_end|>": 1,
            "<|im_start|>": 2,
            "<|unk|>": 3,
        }
        for code in range(32, 127):
            ch = chr(code)
            if ch not in self._vocab:
                self._vocab[ch] = len(self._vocab)
        self._vocab["\n"] = len(self._vocab)
        self._inv = {v: k for k, v in self._vocab.items()}
        self.eos_token = "<|im_end|>"
        self.eos_token_id = self._vocab["<|im_end|>"]
        self.pad_token = "<|pad|>"
        self.pad_token_id = self._vocab["<|pad|>"]
        self.chat_template = None

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids: list[int] = []
        i = 0
        while i < len(text):
            if text.startswith("<|im_end|>", i):
                ids.append(self._vocab["<|im_end|>"])
                i += len("<|im_end|>")
            elif text.startswith("<|im_start|>", i):
                ids.append(self._vocab["<|im_start|>"])
                i += len("<|im_start|>")
            else:
                ids.append(self._vocab.get(text[i], self._vocab["<|unk|>"]))
                i += 1
        return ids

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        specials = {0, 1, 2}
        out = []
        for tid in token_ids:
            if skip_special_tokens and tid in specials:
                continue
            out.append(self._inv.get(int(tid), ""))
        return "".join(out)

    def save_pretrained(self, path: str | Path) -> None:
        out = Path(path)
        out.mkdir(parents=True, exist_ok=True)
        (out / "simple_char_tokenizer.json").write_text(
            json.dumps({"type": "SimpleCharTokenizer"}), encoding="utf-8"
        )


@dataclass
class _TinyLMOutput:
    logits: torch.Tensor
    hidden_states: tuple[torch.Tensor, ...] | None = None


class TinyCausalLM(nn.Module):
    """Lightweight Transformer/GRU Causal LM for fast CPU verification & unit tests."""

    def __init__(self, vocab_size: int = 128, hidden_size: int = 64, num_layers: int = 2) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.gru = nn.GRU(hidden_size, hidden_size, num_layers=num_layers, batch_first=True)
        self.ln = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        output_hidden_states: bool = False,
        **kwargs: Any,
    ) -> _TinyLMOutput:
        h = self.embed(input_ids)
        h, _ = self.gru(h)
        h = self.ln(h)
        logits = self.lm_head(h)
        return _TinyLMOutput(
            logits=logits,
            hidden_states=(h,) if output_hidden_states else None,
        )

    def save_pretrained(self, path: str | Path) -> None:
        out = Path(path)
        out.mkdir(parents=True, exist_ok=True)
        cfg = {
            "model_type": "tiny_causal_lm",
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
        }
        (out / "tiny_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        torch.save(self.state_dict(), out / "tiny_weights.pt")

    @classmethod
    def from_pretrained(cls, path: str | Path) -> TinyCausalLM:
        p = Path(path)
        cfg = json.loads((p / "tiny_config.json").read_text(encoding="utf-8"))
        model = cls(
            vocab_size=cfg["vocab_size"],
            hidden_size=cfg["hidden_size"],
            num_layers=cfg["num_layers"],
        )
        state = torch.load(p / "tiny_weights.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        return model


class LatentStrategyRouter(nn.Module):
    """Optional explicit latent strategy router with MI regularization (RQ3 ablation).

    Implements L_MI = -KL(p_i || sg(p_bar)) from Section 6.4.
    """

    def __init__(self, hidden_size: int, num_tags: int = 3) -> None:
        super().__init__()
        self.num_tags = num_tags
        self.router_head = nn.Linear(hidden_size, num_tags)
        self.tag_bias = nn.Embedding(num_tags, hidden_size)

    def forward(self, last_hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (tag_probs, mi_loss, mean_tag_entropy)."""
        logits = self.router_head(last_hidden)
        probs = F.softmax(logits, dim=-1)
        p_bar = probs.mean(dim=0, keepdim=True).detach().clamp_min(1e-8)
        kl = (probs * (probs.clamp_min(1e-8).log() - p_bar.log())).sum(dim=-1)
        mi_loss = -kl.mean()
        entropy = -(probs * probs.clamp_min(1e-8).log()).sum(dim=-1).mean()
        return probs, mi_loss, entropy


def _infer_hidden_size(model: nn.Module) -> int:
    if hasattr(model, "hidden_size"):
        return int(model.hidden_size)
    cfg = getattr(model, "config", None)
    if cfg is not None and hasattr(cfg, "hidden_size"):
        return int(cfg.hidden_size)
    raise ValueError("Could not infer hidden_size from student model")


class ChoiceStudentModel(nn.Module):
    """Unified wrapper around any HF CausalLM or TinyCausalLM for answer-only EvoDRL."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        enable_latent_routing: bool = False,
        num_strategy_tags: int = 3,
        preferred_eos: str = "<|im_end|>",
    ) -> None:
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.eos_token_id = ensure_eos_and_pad_tokens(tokenizer, preferred_eos=preferred_eos)
        self.pad_token_id = int(tokenizer.pad_token_id)
        self.router: LatentStrategyRouter | None = None
        if enable_latent_routing:
            self.router = LatentStrategyRouter(
                hidden_size=_infer_hidden_size(model),
                num_tags=num_strategy_tags,
            )

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str | Path,
        device: str | torch.device | None = None,
        bf16: bool = True,
        use_lora: bool = False,
        lora_r: int = 16,
        lora_alpha: int = 32,
        enable_latent_routing: bool = False,
        num_strategy_tags: int = 3,
    ) -> ChoiceStudentModel:
        """Load either a TinyCausalLM checkpoint or a HuggingFace AutoModelForCausalLM."""
        p = Path(model_name_or_path)
        if str(model_name_or_path) == "tiny-debug":
            tok = SimpleCharTokenizer()
            model: nn.Module = TinyCausalLM(vocab_size=tok.vocab_size)
        elif (p / "tiny_config.json").exists():
            tok = SimpleCharTokenizer()
            model = TinyCausalLM.from_pretrained(p)
        else:
            try:
                from transformers import AutoModelForCausalLM, AutoTokenizer
            except ImportError as exc:
                raise ImportError(
                    "transformers is required to load HuggingFace models. "
                    "Install with: pip install 'distilling-sparse-data-slm[hf]'"
                ) from exc

            tok = AutoTokenizer.from_pretrained(str(model_name_or_path), trust_remote_code=True)
            ensure_eos_and_pad_tokens(tok)
            dtype = torch.bfloat16 if (bf16 and torch.cuda.is_available()) else torch.float32
            model = AutoModelForCausalLM.from_pretrained(
                str(model_name_or_path),
                torch_dtype=dtype,
                trust_remote_code=True,
            )
            if use_lora:
                try:
                    from peft import LoraConfig, get_peft_model
                except ImportError as exc:
                    raise ImportError(
                        "peft is required when use_lora=True. "
                        "Install with: pip install 'distilling-sparse-data-slm[peft]'"
                    ) from exc
                lora_cfg = LoraConfig(
                    r=lora_r,
                    lora_alpha=lora_alpha,
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                    bias="none",
                    task_type="CAUSAL_LM",
                )
                model = get_peft_model(model, lora_cfg)

        wrapper = cls(
            model=model,
            tokenizer=tok,
            enable_latent_routing=enable_latent_routing,
            num_strategy_tags=num_strategy_tags,
        )
        if enable_latent_routing and (p / "latent_router.pt").exists():
            wrapper.router.load_state_dict(  # type: ignore[union-attr]
                torch.load(p / "latent_router.pt", map_location="cpu", weights_only=True)
            )

        target_device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        wrapper.to(target_device)
        return wrapper

    def save_pretrained(self, output_dir: str | Path) -> Path:
        """Save model & tokenizer in native parameter layout (Appendix C fix #1)."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        model_to_save = self.model
        # Merge LoRA weights if applicable so downstream RL loads clean native weights
        if hasattr(model_to_save, "merge_and_unload"):
            model_to_save = model_to_save.merge_and_unload()
        model_to_save.save_pretrained(out)
        self.tokenizer.save_pretrained(out)
        if self.router is not None:
            torch.save(self.router.state_dict(), out / "latent_router.pt")
        return out

    def collate_prompts(
        self, encoded_list: Sequence[EncodedChoicePrompt]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Right-pad prompt_ids and return (input_ids, attention_mask, last_token_positions)."""
        max_len = max(len(e.prompt_ids) for e in encoded_list)
        bsz = len(encoded_list)
        input_ids = torch.full((bsz, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        last_pos = torch.zeros(bsz, dtype=torch.long)
        for i, enc in enumerate(encoded_list):
            n = len(enc.prompt_ids)
            input_ids[i, :n] = torch.tensor(enc.prompt_ids, dtype=torch.long)
            attention_mask[i, :n] = 1
            last_pos[i] = n - 1
        return input_ids.to(self.device), attention_mask.to(self.device), last_pos.to(self.device)

    def get_choice_logits(
        self,
        encoded_list: Sequence[EncodedChoicePrompt],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Extract exact logits over the C choice tokens at the assistant's answer position.

        Returns:
            choice_logits: Tensor of shape (B, C) in float32.
            aux: Optional dict with 'mi_loss' and 'router_entropy' when latent routing is enabled.
        """
        input_ids, attention_mask, last_pos = self.collate_prompts(encoded_list)
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=(self.router is not None),
        )
        batch_idx = torch.arange(len(encoded_list), device=self.device)
        next_token_logits = out.logits[batch_idx, last_pos, :].float()  # (B, V)

        # Gather per-example choice token logits (supports variable C if uniform in batch)
        choice_id_tensor = torch.tensor(
            [e.choice_token_ids for e in encoded_list], dtype=torch.long, device=self.device
        )
        choice_logits = torch.gather(next_token_logits, dim=-1, index=choice_id_tensor)

        aux: dict[str, torch.Tensor] = {}
        if self.router is not None and out.hidden_states is not None:
            last_h = out.hidden_states[-1][batch_idx, last_pos, :].float()
            _, mi_loss, entropy = self.router(last_h)
            aux["mi_loss"] = mi_loss
            aux["router_entropy"] = entropy

        return choice_logits, aux

    def compute_answer_only_sft_loss(
        self,
        encoded_list: Sequence[EncodedChoicePrompt],
        target_choices: Sequence[int],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute exact answer-only cross-entropy supervising [choice_tok, eos_tok]."""
        seqs: list[list[int]] = []
        lbls: list[list[int]] = []
        for enc, tgt in zip(encoded_list, target_choices):
            inp, lab = enc.build_sft_sequence(target_choice=tgt)
            seqs.append(inp)
            lbls.append(lab)

        max_len = max(len(s) for s in seqs)
        bsz = len(seqs)
        input_ids = torch.full((bsz, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        labels = torch.full((bsz, max_len), -100, dtype=torch.long)

        for i, (s, l) in enumerate(zip(seqs, lbls)):
            n = len(s)
            input_ids[i, :n] = torch.tensor(s, dtype=torch.long)
            attention_mask[i, :n] = 1
            labels[i, :n] = torch.tensor(l, dtype=torch.long)

        input_ids = input_ids.to(self.device)
        attention_mask = attention_mask.to(self.device)
        labels = labels.to(self.device)

        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=(self.router is not None),
        )
        shift_logits = out.logits[:, :-1, :].contiguous().float()
        shift_labels = labels[:, 1:].contiguous()
        ce_loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
        )

        aux: dict[str, torch.Tensor] = {}
        if self.router is not None and out.hidden_states is not None:
            last_prompt_pos = torch.tensor(
                [len(e.prompt_ids) - 1 for e in encoded_list], dtype=torch.long, device=self.device
            )
            batch_idx = torch.arange(bsz, device=self.device)
            last_h = out.hidden_states[-1][batch_idx, last_prompt_pos, :].float()
            _, mi_loss, entropy = self.router(last_h)
            aux["mi_loss"] = mi_loss
            aux["router_entropy"] = entropy

        return ce_loss, aux

    def compute_soft_kl_loss(
        self,
        encoded_list: Sequence[EncodedChoicePrompt],
        target_probs: Sequence[Sequence[float]],
    ) -> torch.Tensor:
        """Compute forward KL D_KL(q || pi_theta) over the C discrete choice logits."""
        choice_logits, _ = self.get_choice_logits(encoded_list)
        log_pi = F.log_softmax(choice_logits, dim=-1)
        q = torch.tensor(target_probs, dtype=torch.float32, device=self.device).clamp_min(1e-8)
        q = q / q.sum(dim=-1, keepdim=True)
        kl = (q * (q.log() - log_pi)).sum(dim=-1)
        return kl.mean()

    @torch.no_grad()
    def predict_probabilities(
        self,
        examples: Sequence[Any],
        formatter: AnswerOnlyFormatter,
        batch_size: int = 32,
    ) -> list[list[float]]:
        """Compute predictive probability distributions pi_theta(. | x) over candidates."""
        was_training = self.training
        self.eval()
        all_probs: list[list[float]] = []

        # Group contiguous same-C batches cleanly
        idx = 0
        n = len(examples)
        while idx < n:
            c0 = examples[idx].num_candidates
            end = min(n, idx + batch_size)
            while end > idx + 1 and any(ex.num_candidates != c0 for ex in examples[idx:end]):
                end -= 1
            batch = examples[idx:end]
            encoded = [formatter.encode(ex) for ex in batch]
            logits, _ = self.get_choice_logits(encoded)
            probs = F.softmax(logits, dim=-1).cpu().tolist()
            all_probs.extend(probs)
            idx = end

        if was_training:
            self.train()
        return all_probs
