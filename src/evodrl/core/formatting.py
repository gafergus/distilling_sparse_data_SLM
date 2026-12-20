"""Byte-identical chat-template formatting and answer-only tokenization.

Implements the paper's Appendix C engineering safeguards:
  1. Single canonical prompt/chat-template renderer shared across Stage 2 SFT,
     Stage 3 RL, and Evaluation so tokenization is byte-identical.
  2. Automatic EOS token verification/patching (e.g., '<|im_end|>' on base
     checkpoints that omit an explicit chat EOS token).
  3. Answer-only supervision masks: loss is applied ONLY to the discrete choice
     token (e.g., '1'..'C' or 'A'..'Z') and the EOS token.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from evodrl.core.schema import DecisionExample
from evodrl.core.tasks import TaskAdapter


class TokenizerLike(Protocol):
    eos_token: str | None
    eos_token_id: int | None
    pad_token: str | None
    pad_token_id: int | None

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]: ...
    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = False) -> str: ...


def ensure_eos_and_pad_tokens(tokenizer: Any, preferred_eos: str = "<|im_end|>") -> int:
    """Ensure the tokenizer has a valid EOS and PAD token ID.

    Addresses Appendix C fix #3: base checkpoints such as Qwen3.5-0.8B-Base may lack
    a configured chat EOS token ('<|im_end|>'). If present in vocab, bind it as EOS;
    otherwise fall back to existing eos_token_id.
    """
    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    if preferred_eos in vocab:
        eos_id = int(vocab[preferred_eos])
        if getattr(tokenizer, "eos_token_id", None) is None or tokenizer.eos_token != preferred_eos:
            tokenizer.eos_token = preferred_eos
            tokenizer.eos_token_id = eos_id
    elif getattr(tokenizer, "eos_token_id", None) is None:
        if hasattr(tokenizer, "add_special_tokens"):
            tokenizer.add_special_tokens({"eos_token": preferred_eos})
        else:
            raise ValueError("Tokenizer has no eos_token_id and cannot add special tokens")

    if getattr(tokenizer, "pad_token_id", None) is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    return int(tokenizer.eos_token_id)


@dataclass
class EncodedChoicePrompt:
    """Tokenized prompt ready for answer-only SFT, RL, or inference."""

    prompt_ids: list[int]
    choice_token_ids: list[int]
    eos_token_id: int
    label: int | None = None

    def build_sft_sequence(self, target_choice: int | None = None) -> tuple[list[int], list[int]]:
        """Build (input_ids, labels) with supervision strictly on [choice_tok, eos_tok]."""
        choice_idx = self.label if target_choice is None else target_choice
        if choice_idx is None:
            raise ValueError("target_choice or self.label must be provided for SFT sequence")
        choice_tok = self.choice_token_ids[choice_idx]
        input_ids = list(self.prompt_ids) + [choice_tok, self.eos_token_id]
        labels = [-100] * len(self.prompt_ids) + [choice_tok, self.eos_token_id]
        return input_ids, labels


class AnswerOnlyFormatter:
    """Canonical byte-identical chat-template formatter shared by SFT, RL, and Inference."""

    def __init__(
        self,
        task: TaskAdapter,
        tokenizer: Any,
        system_prompt: str | None = None,
        max_seq_len: int = 2048,
        preferred_eos: str = "<|im_end|>",
    ) -> None:
        self.task = task
        self.tokenizer = tokenizer
        self.system_prompt = system_prompt or task.default_system_prompt()
        self.max_seq_len = max_seq_len
        self.eos_token_id = ensure_eos_and_pad_tokens(tokenizer, preferred_eos=preferred_eos)
        self._choice_token_cache: dict[str, int] = {}

    def render_prompt_text(self, example: DecisionExample) -> str:
        """Render the exact prompt string up to the assistant's answer digit."""
        user_content = self.task.format_user_prompt(example)
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_content},
        ]
        if hasattr(self.tokenizer, "apply_chat_template") and getattr(
            self.tokenizer, "chat_template", None
        ):
            return str(
                self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        # Fallback canonical ChatML template (byte-identical across SFT/RL/Eval)
        return (
            f"<|im_start|>system\n{self.system_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{user_content}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

    def resolve_choice_token_id(self, label_str: str) -> int:
        """Resolve a single choice label ('1'..'C' or 'A'..'Z') to its exact token ID."""
        if label_str in self._choice_token_cache:
            return self._choice_token_cache[label_str]
        ids = self.tokenizer.encode(label_str, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(
                f"Choice label '{label_str}' tokenized into {len(ids)} tokens ({ids}); "
                "use single-token labels (e.g., 1..9 or A..Z)."
            )
        self._choice_token_cache[label_str] = int(ids[0])
        return int(ids[0])

    def choice_token_ids(self, num_candidates: int) -> list[int]:
        return [
            self.resolve_choice_token_id(lbl) for lbl in self.task.choice_labels(num_candidates)
        ]

    def encode(self, example: DecisionExample) -> EncodedChoicePrompt:
        """Encode an example into prompt token IDs, candidate choice token IDs, and EOS."""
        prompt_text = self.render_prompt_text(example)
        prompt_ids = list(self.tokenizer.encode(prompt_text, add_special_tokens=False))
        # Reserve 2 tokens for [choice_tok, eos_tok]
        max_prompt_len = max(16, self.max_seq_len - 2)
        if len(prompt_ids) > max_prompt_len:
            # Keep tail (contains candidates & guidance) + small prefix
            head_len = min(64, max_prompt_len // 4)
            tail_len = max_prompt_len - head_len
            prompt_ids = prompt_ids[:head_len] + prompt_ids[-tail_len:]

        return EncodedChoicePrompt(
            prompt_ids=prompt_ids,
            choice_token_ids=self.choice_token_ids(example.num_candidates),
            eos_token_id=self.eos_token_id,
            label=example.label,
        )
