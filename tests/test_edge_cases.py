from types import SimpleNamespace

import pytest

from src.constrained_decoder import ConstrainedDecoder, DecodingError
from src.schema_fsm import FunctionSpec


class _Encoding:
    def __init__(self, token_id: int) -> None:
        self.token_id = token_id

    def tolist(self) -> list[list[int]]:
        return [[self.token_id]]


class _FakeLLM:
    def __init__(self, yes_logit: float = 0.0, no_logit: float = 0.0) -> None:
        self.logits = [0.0, yes_logit, no_logit]

    def encode(self, text: str) -> _Encoding:
        if text.strip().lower() == "yes":
            return _Encoding(1)
        if text.strip().lower() == "no":
            return _Encoding(2)
        return _Encoding(0)

    def get_logits_from_input_ids(self, _input_ids: list[int]) -> list[float]:
        return self.logits


def _decoder(
    *functions: FunctionSpec,
    yes_logit: float = 0.0,
    no_logit: float = 0.0,
) -> ConstrainedDecoder:
    return ConstrainedDecoder(
        llm=_FakeLLM(yes_logit, no_logit),
        functions=list(functions),
        vocab={},
        min_match_margin=1.0,
    )


def test_empty_template_is_valid_when_explicitly_requested() -> None:
    spec = FunctionSpec(
        name="fn_format_template",
        parameters={"template": "string"},
    )
    decoder = _decoder(spec)

    assert decoder._validate_parameters(
        "Format template: ", spec, {"template": ""}
    ) == {"template": ""}


def test_large_numeric_arguments_are_grounded() -> None:
    spec = FunctionSpec(
        name="fn_multiply_numbers",
        parameters={"a": "number", "b": "number"},
    )
    decoder = _decoder(spec)
    prompt = "Multiply 9876543210123 and 123456789012345"

    assert decoder._validate_parameters(
        prompt,
        spec,
        {"a": 9876543210123, "b": 123456789012345},
    ) == {"a": 9876543210123.0, "b": 123456789012345.0}


def test_template_preserves_quotes_braces_and_backslashes() -> None:
    spec = FunctionSpec(
        name="fn_format_template",
        parameters={"template": "string"},
    )
    decoder = _decoder(spec)
    template = r'Say "hello" to {name} \ path'
    prompt = f"Format template: {template}"

    assert decoder._validate_parameters(
        prompt, spec, {"template": "incorrect model output"}
    ) == {"template": template}


@pytest.mark.parametrize(
    ("spec", "prompt", "parameters", "message"),
    [
        (
            FunctionSpec(
                name="fn_multiply_numbers",
                parameters={"a": "number", "b": "number"},
            ),
            "Multiply 3 and 5",
            {"a": "3", "b": 5},
            "'a' must be a number",
        ),
        (
            FunctionSpec(
                name="fn_is_even",
                parameters={"n": "integer"},
            ),
            "Is 4 even?",
            {"n": True},
            "'n' must be an integer",
        ),
        (
            FunctionSpec(
                name="fn_format_template",
                parameters={"template": "string"},
            ),
            "Format template: hello",
            {"template": 4},
            "'template' must be a string",
        ),
    ],
)
def test_wrong_parameter_types_are_rejected(
    spec: FunctionSpec,
    prompt: str,
    parameters: dict[str, object],
    message: str,
) -> None:
    decoder = _decoder(spec)

    with pytest.raises(DecodingError, match=message):
        decoder._validate_parameters(prompt, spec, parameters)


def test_ambiguous_match_is_rejected_below_confidence_margin() -> None:
    spec = FunctionSpec(
        name="fn_multiply_numbers",
        parameters={"a": "number", "b": "number"},
    )
    decoder = _decoder(spec, yes_logit=0.5, no_logit=0.0)

    with pytest.raises(DecodingError, match="No available function matches"):
        decoder._verify_match(
            SimpleNamespace(request="What is the result?"),
            spec.name,
        )


def test_multiple_parameters_are_validated_independently() -> None:
    spec = FunctionSpec(
        name="fn_multiply_numbers",
        parameters={"a": "number", "b": "number"},
    )
    decoder = _decoder(spec)

    assert decoder._validate_parameters(
        "Multiply 3 and 5",
        spec,
        {"a": 3, "b": 5},
    ) == {"a": 3.0, "b": 5.0}
