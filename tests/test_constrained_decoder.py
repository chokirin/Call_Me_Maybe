from src.constrained_decoder import ConstrainedDecoder
from src.schema_fsm import FunctionSpec


class EncodedInput:
    def tolist(self) -> list[list[int]]:
        return [[0]]


class FakeLLM:
    def encode(self, text: str) -> EncodedInput:
        return EncodedInput()

    def get_logits_from_input_ids(
        self, input_ids: list[int]
    ) -> list[float]:
        return [0.0, 1.0]


class BatchFakeLLM(FakeLLM):
    def __init__(self) -> None:
        self.batch_sizes: list[int] = []

    def get_best_tokens_from_input_ids_batch(
        self,
        input_ids_batch: list[list[int]],
        allowed_token_ids_batch: list[list[int]],
    ) -> list[int | None]:
        self.batch_sizes.append(len(input_ids_batch))
        return [
            max(allowed, key=lambda token: token)
            if allowed
            else None
            for allowed in allowed_token_ids_batch
        ]


def test_generation_uses_allowed_sdk_methods_and_python_selection() -> None:
    decoder = ConstrainedDecoder(
        llm=FakeLLM(),
        functions=[
            FunctionSpec(name="x", parameters={}),
            FunctionSpec(name="y", parameters={}),
        ],
        vocab={0: 'x"', 1: 'y"'},
    )

    assert decoder.generate_json("choose a function") == (
        '{"name": "y", "parameters": {}}'
    )


def test_generation_batches_prompts_and_preserves_input_order() -> None:
    llm = BatchFakeLLM()
    decoder = ConstrainedDecoder(
        llm=llm,
        functions=[
            FunctionSpec(name="x", parameters={}),
            FunctionSpec(name="y", parameters={}),
        ],
        vocab={0: 'x"', 1: 'y"'},
    )

    assert decoder.generate_json_batch(
        ["first request", "second request"], batch_size=2
    ) == [
        '{"name": "y", "parameters": {}}',
        '{"name": "y", "parameters": {}}',
    ]
    assert llm.batch_sizes == [2]
