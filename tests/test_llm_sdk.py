from types import SimpleNamespace

import torch

from llm_sdk import Small_LLM_Model


class FakeModel:
    def __init__(self) -> None:
        self.calls: list[tuple[torch.Tensor, object | None]] = []
        self.caches: list[object] = []

    def __call__(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        cache: object | None,
        use_cache: bool,
        cache_position: torch.Tensor,
    ) -> SimpleNamespace:
        self.calls.append((input_ids.clone(), cache))
        batch, sequence = input_ids.shape
        logits = torch.zeros((batch, sequence, 3))
        logits[:, -1, :] = torch.tensor([0.0, 1.0, 2.0])
        cache = object()
        self.caches.append(cache)
        return SimpleNamespace(logits=logits, past_key_values=cache)


class FakeTokenizer:
    pad_token_id = 0


def test_batched_inference_reuses_kv_cache_for_appended_tokens() -> None:
    model = FakeModel()
    llm = object.__new__(Small_LLM_Model)
    llm._device = "cpu"
    llm._model = model
    llm._tokenizer = FakeTokenizer()
    llm.reset_cache()

    assert llm.get_best_tokens_from_input_ids_batch(
        [[1, 2], [3]],
        [[0, 2], [1, 2]],
    ) == [2, 2]
    assert llm.get_best_tokens_from_input_ids_batch(
        [[1, 2, 4], [3]],
        [[0, 1], []],
    ) == [1, None]
    assert llm.get_best_tokens_from_input_ids_batch(
        [[1, 2, 4, 5], [3, 6]],
        [[0, 2], [0, 1]],
    ) == [2, 1]

    assert [call[0].shape[1] for call in model.calls] == [2, 1, 1]
    assert model.calls[1][1] is model.caches[0]
