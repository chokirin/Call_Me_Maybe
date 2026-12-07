# ABOUTME: LLM SDK for local model inference using Hugging Face transformers.
# ABOUTME: Provides Small_LLM_Model class for loading and running causal language models.

import inspect
import time
from typing import Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizer, PreTrainedModel, logging
from huggingface_hub import hf_hub_download
import os
import warnings
from typing import Any


logging.set_verbosity_error()  # keep the console clean


def _supports_cuda_capability(
    capability: tuple[int, int], architectures: list[str]
) -> bool:
    major, minor = capability
    for architecture in architectures:
        kind, _, version = architecture.partition("_")
        if kind not in {"sm", "compute"} or not version.isdigit():
            continue
        arch_major, arch_minor = divmod(int(version), 10)
        if kind == "sm" and arch_major == major and arch_minor <= minor:
            return True
        if kind == "compute" and (arch_major, arch_minor) <= capability:
            return True
    return False


def _select_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if not torch.cuda.is_available():
        return "cpu"

    capability = torch.cuda.get_device_capability()
    if _supports_cuda_capability(capability, torch.cuda.get_arch_list()):
        return "cuda"

    warnings.warn(
        f"CUDA device {torch.cuda.get_device_name()} has compute "
        f"capability {capability}, which is not supported by this "
        "PyTorch build; falling back to CPU.",
        RuntimeWarning,
        stacklevel=2,
    )
    return "cpu"


class Small_LLM_Model:
    """Utility class wrapping a lightweight Hugging Face causal-LM for fast, low-memory experimentation.

    Parameters
    ----------
    model_name: str, default="Qwen/Qwen3-0.6B"
        Identifier of the model on the HF Hub.
    device: str | None, default=None
    Computation device. If *None* we automatically select ``mps`` when available on macOS,
    a CUDA device supported by this PyTorch build, or ``cpu`` otherwise.
    dtype: torch.dtype | None, default=None
        Numerical precision. When using a GPU or MPS we default to ``float16`` to keep memory
        usage reasonable; on CPU we keep ``float32`` for maximum compatibility.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-0.6B",
        *,
        device: str | None = None,
        dtype: torch.dtype | None = None,
        trust_remote_code: bool = True,
    ) -> None:
        self._model_name = model_name

        # Auto-select device with priority: mps > supported cuda > cpu.
        if device is None:
            device = _select_device()
        self._device = device
        self.reset_cache()

        if dtype is None:
            dtype = torch.float16 if self._device in ["cuda", "mps"] else torch.float32
        self._dtype = dtype

        # --- load tokenizer & model -------------------------------------------------
        self._tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=trust_remote_code
        )
        if self._tokenizer.pad_token_id is None:
            # ensure we have a pad token to keep batch helpers happy
            self._tokenizer.pad_token_id = self._tokenizer.eos_token_id

        self._model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=self._dtype,
            trust_remote_code=trust_remote_code,
        )
        self._cache_argument = (
            "cache"
            if "cache" in inspect.signature(self._model.forward).parameters
            else "past_key_values"
        )
        self._model.to(self._device)
        self._model.eval()

        # switch to inference-only mode
        for p in self._model.parameters():
            p.requires_grad = False


    def encode(self, text: str) -> torch.Tensor:
        """Tokenise *text* and return a 2-D ``input_ids`` tensor on the target device."""
        ids = self._tokenizer.encode(text, add_special_tokens=False)
        return torch.tensor([ids], device=self._device, dtype=torch.long)


    def decode(self, ids: torch.Tensor | list[int]) -> str:
        """Inverse of :py:meth:`encode`. Removes special tokens."""
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        return self._tokenizer.decode(ids, skip_special_tokens=True)

    def reset_cache(self) -> None:
        """Release autoregressive state before starting another prompt batch."""
        self._cached_input_ids: list[list[int]] | None = None
        self._cached_attention_mask: torch.Tensor | None = None
        self._cached_logits: torch.Tensor | None = None
        self._past_key_values: Any = None

    def _get_logits_batch(
        self, input_ids_batch: list[list[int]]
    ) -> torch.Tensor:
        """Return next-token logits while reusing any matching KV cache."""
        if not input_ids_batch:
            raise ValueError("At least one input sequence is required.")
        if any(not ids for ids in input_ids_batch):
            raise ValueError("Input sequences must not be empty.")

        normalized_ids = [
            [int(token) for token in ids] for ids in input_ids_batch
        ]
        cache_valid = (
            self._cached_input_ids is not None
            and self._past_key_values is not None
            and self._cached_attention_mask is not None
            and self._cached_logits is not None
            and len(self._cached_input_ids) == len(normalized_ids)
            and all(
                len(previous) <= len(current)
                and current[: len(previous)] == previous
                for previous, current in zip(
                    self._cached_input_ids, normalized_ids
                )
            )
        )
        if not cache_valid:
            self.reset_cache()

        previous_ids = self._cached_input_ids or [[] for _ in normalized_ids]
        pending = [
            current[len(previous):]
            for previous, current in zip(previous_ids, normalized_ids)
        ]
        if not any(pending):
            if self._cached_logits is None:
                raise RuntimeError("Cached logits are unavailable.")
            return self._cached_logits

        batch_size = len(normalized_ids)
        sequence_length = max(len(ids) for ids in pending)
        pad_token_id = self._tokenizer.pad_token_id
        input_tensor = torch.full(
            (batch_size, sequence_length),
            pad_token_id,
            device=self._device,
            dtype=torch.long,
        )
        current_mask = torch.zeros(
            (batch_size, sequence_length),
            device=self._device,
            dtype=torch.long,
        )
        for row, ids in enumerate(pending):
            if ids:
                input_tensor[row, -len(ids):] = torch.tensor(
                    ids, device=self._device, dtype=torch.long
                )
                current_mask[row, -len(ids):] = 1

        if cache_valid and self._cached_attention_mask is not None:
            attention_mask = torch.cat(
                (self._cached_attention_mask, current_mask), dim=1
            )
            cache_offset = self._cached_attention_mask.shape[1]
            past_key_values = self._past_key_values
        else:
            attention_mask = current_mask
            cache_offset = 0
            past_key_values = None

        position_ids = attention_mask.cumsum(dim=-1) - 1
        position_ids.masked_fill_(attention_mask == 0, 0)
        position_ids = position_ids[:, -sequence_length:]
        cache_position = torch.arange(
            cache_offset,
            cache_offset + sequence_length,
            device=self._device,
        )

        try:
            cache_argument = getattr(self, "_cache_argument", "cache")
            with torch.inference_mode():
                output = self._model(
                    input_ids=input_tensor,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    use_cache=True,
                    cache_position=cache_position,
                    **{cache_argument: past_key_values},
                )
            current_logits = output.logits[:, -1, :]
            if cache_valid and self._cached_logits is not None:
                logits = torch.stack(
                    [
                        current_logits[row]
                        if pending[row]
                        else self._cached_logits[row]
                        for row in range(batch_size)
                    ]
                )
            else:
                logits = current_logits
            self._cached_input_ids = normalized_ids
            self._cached_attention_mask = attention_mask
            self._cached_logits = logits
            self._past_key_values = output.past_key_values
            return logits
        except Exception:
            self.reset_cache()
            raise

    def get_best_tokens_from_input_ids_batch(
        self,
        input_ids_batch: list[list[int]],
        allowed_token_ids_batch: list[list[int]],
    ) -> list[int | None]:
        """Choose each row's highest-logit allowed token in one model call."""
        if len(input_ids_batch) != len(allowed_token_ids_batch):
            raise ValueError(
                "Inputs and allowed-token rows must have equal length."
            )
        if not any(allowed_token_ids_batch):
            return [None] * len(input_ids_batch)

        logits = self._get_logits_batch(input_ids_batch)
        selected: list[int | None] = []
        for row, allowed in enumerate(allowed_token_ids_batch):
            if not allowed:
                selected.append(None)
                continue
            indices = torch.tensor(
                allowed, device=self._device, dtype=torch.long
            )
            best_index = int(
                torch.argmax(logits[row].index_select(0, indices)).item()
            )
            selected.append(int(allowed[best_index]))
        return selected

    def get_logits_from_input_ids(self, input_ids: list[int]) -> list[float]:
        """
        Given a list of input token ids, return the raw logits (no softmax) for the next token.
        """
        return self._get_logits_batch([input_ids])[0].tolist()


    def get_path_to_vocab_file(self) -> str:
        vocab_file_name = self._tokenizer.vocab_files_names.get('vocab_file', "vocab.json")
        vocab_path = hf_hub_download(
            repo_id=self._model_name,
            filename=vocab_file_name
        )
        return vocab_path


    def get_path_to_merges_file(self) -> str:
        merges_file_name = self._tokenizer.vocab_files_names.get('merges_file', "merges.txt")
        merges_path = hf_hub_download(
            repo_id=self._model_name,
            filename=merges_file_name
        )
        return merges_path


    def get_path_to_tokenizer_file(self) -> str:
        tokenizer_file_name = self._tokenizer.vocab_files_names.get('tokenizer_file', "tokenizer.json")
        tokenizer_path = hf_hub_download(
            repo_id=self._model_name,
            filename=tokenizer_file_name
        )
        return tokenizer_path
