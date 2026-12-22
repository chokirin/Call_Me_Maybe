import pytest

from src.constrained_decoder import ConstrainedDecoder, DecodingError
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


def test_build_prompt_distinguishes_arithmetic_operations() -> None:
    decoder = ConstrainedDecoder(
        llm=FakeLLM(),
        functions=[
            FunctionSpec(
                name="fn_add_numbers",
                parameters={"a": "number", "b": "number"},
                description="Add numbers and return their sum.",
            ),
            FunctionSpec(
                name="fn_multiply_numbers",
                parameters={"a": "number", "b": "number"},
                description="Multiply numbers and return their product.",
            ),
            FunctionSpec(
                name="fn_subtract_numbers",
                parameters={"a": "number", "b": "number"},
                description="Subtract numbers and return the difference.",
            ),
            FunctionSpec(
                name="fn_divide_numbers",
                parameters={"a": "number", "b": "number"},
                description="Divide numbers and return the quotient.",
            ),
        ],
        vocab={},
    )

    prompt = decoder.build_prompt("What is the sum of 3 and 5?")

    assert "Choose by the requested operation" in prompt
    assert "sum/add/plus means addition" in prompt
    assert "difference/subtract/minus means subtraction" in prompt
    assert "quotient/divide/divided by means division" in prompt


def test_parse_rejects_numeric_arguments_absent_from_request() -> None:
    decoder = ConstrainedDecoder(
        llm=FakeLLM(),
        functions=[
            FunctionSpec(
                name="fn_multiply_numbers",
                parameters={"a": "number", "b": "number"},
            )
        ],
        vocab={},
    )

    with pytest.raises(DecodingError, match="not present in the request"):
        decoder._parse_result(
            "What is the product of ?",
            '{"name": "fn_multiply_numbers", '
            '"parameters": {"a": 2, "b": 3}}',
        )


def test_parse_accepts_numeric_arguments_present_in_request() -> None:
    decoder = ConstrainedDecoder(
        llm=FakeLLM(),
        functions=[
            FunctionSpec(
                name="fn_multiply_numbers",
                parameters={"a": "number", "b": "number"},
            )
        ],
        vocab={},
    )

    result = decoder._parse_result(
        "What is the product of 12 and 3?",
        '{"name": "fn_multiply_numbers", '
        '"parameters": {"a": 12, "b": 3}}',
    )

    assert result.parameters == {"a": 12.0, "b": 3.0}


def test_parse_rejects_reusing_one_numeric_mention_for_two_arguments() -> None:
    decoder = ConstrainedDecoder(
        llm=FakeLLM(),
        functions=[
            FunctionSpec(
                name="fn_multiply_numbers",
                parameters={"a": "number", "b": "number"},
            )
        ],
        vocab={},
    )

    with pytest.raises(DecodingError, match="not present in the request"):
        decoder._parse_result(
            "What is the product of 12 and ?",
            '{"name": "fn_multiply_numbers", '
            '"parameters": {"a": 12, "b": 12}}',
        )


def test_parse_rejects_string_argument_not_copied_from_request() -> None:
    decoder = ConstrainedDecoder(
        llm=FakeLLM(),
        functions=[
            FunctionSpec(
                name="fn_format_template",
                parameters={"template": "string"},
            )
        ],
        vocab={},
    )

    with pytest.raises(DecodingError, match="not present in the request"):
        decoder._parse_result(
            'Format template: Say "hello" to {name}',
            '{"name": "fn_format_template", '
            '"parameters": {"template": "Say {name} hello to {name}"}}',
        )


def test_parse_trims_unrequested_edge_spaces() -> None:
    decoder = ConstrainedDecoder(
        llm=FakeLLM(),
        functions=[
            FunctionSpec(
                name="fn_read_file",
                parameters={"path": "string", "encoding": "string"},
            )
        ],
        vocab={},
    )

    result = decoder._parse_result(
        "Read the file at /home/user/data.json with utf-8 encoding",
        '{"name": "fn_read_file", '
        '"parameters": {"path": " /home/user/data.json", '
        '"encoding": "utf-8"}}',
    )

    assert result.parameters == {
        "path": "/home/user/data.json",
        "encoding": "utf-8",
    }


def test_parse_preserves_explicitly_quoted_edge_spaces() -> None:
    decoder = ConstrainedDecoder(
        llm=FakeLLM(),
        functions=[
            FunctionSpec(
                name="fn_format_template",
                parameters={"template": "string"},
            )
        ],
        vocab={},
    )

    result = decoder._parse_result(
        "Format template: ' Hello '",
        '{"name": "fn_format_template", '
        '"parameters": {"template": " Hello "}}',
    )

    assert result.parameters == {"template": " Hello "}


def test_parse_accepts_explicitly_requested_empty_string() -> None:
    decoder = ConstrainedDecoder(
        llm=FakeLLM(),
        functions=[
            FunctionSpec(
                name="fn_format_template",
                parameters={"template": "string"},
            )
        ],
        vocab={},
    )
    raw = (
        '{"name": "fn_format_template", '
        '"parameters": {"template": ""}}'
    )

    state = decoder._fsm.advance(decoder._fsm.initial_state(), raw)

    assert decoder._fsm.is_done(state)
    assert decoder._parse_result('Format template: ""', raw).parameters == {
        "template": ""
    }


def test_parse_accepts_large_finite_numbers() -> None:
    decoder = ConstrainedDecoder(
        llm=FakeLLM(),
        functions=[
            FunctionSpec(
                name="fn_large_values",
                parameters={"count": "integer", "amount": "number"},
            )
        ],
        vocab={},
    )
    raw = (
        '{"name": "fn_large_values", '
        '"parameters": {"count": 123456789012345678901234567890, '
        '"amount": 1e100}}'
    )

    result = decoder._parse_result(
        "count 123456789012345678901234567890 amount 1e100",
        raw,
    )

    assert result.parameters == {
        "count": 123456789012345678901234567890,
        "amount": 1e100,
    }
    assert decoder._fsm.is_done(
        decoder._fsm.advance(decoder._fsm.initial_state(), raw)
    )


def test_parse_rejects_overflowing_number() -> None:
    decoder = ConstrainedDecoder(
        llm=FakeLLM(),
        functions=[
            FunctionSpec(
                name="fn_large_value",
                parameters={"amount": "number"},
            )
        ],
        vocab={},
    )

    with pytest.raises(DecodingError):
        decoder._parse_result(
            "amount 1e999",
            '{"name": "fn_large_value", '
            '"parameters": {"amount": 1e999}}',
        )


def test_parse_accepts_regex_derived_from_number_description() -> None:
    decoder = ConstrainedDecoder(
        llm=FakeLLM(),
        functions=[
            FunctionSpec(
                name="fn_substitute_string_with_regex",
                parameters={
                    "source_string": "string",
                    "regex": "string",
                    "replacement": "string",
                },
            )
        ],
        vocab={},
    )

    result = decoder._parse_result(
        'Replace all numbers in "Hello 34 I am 233" with NUMBERS',
        '{"name": "fn_substitute_string_with_regex", '
        '"parameters": {"source_string": "Hello 34 I am 233", '
        '"regex": "([0-9]+)", "replacement": "NUMBERS"}}',
    )

    assert result.parameters["regex"] == "([0-9]+)"


def test_parse_accepts_vowel_regex_and_asterisk_replacement() -> None:
    decoder = ConstrainedDecoder(
        llm=FakeLLM(),
        functions=[
            FunctionSpec(
                name="fn_substitute_string_with_regex",
                parameters={
                    "source_string": "string",
                    "regex": "string",
                    "replacement": "string",
                },
            )
        ],
        vocab={},
    )

    result = decoder._parse_result(
        "Replace all vowels in 'Programming is fun' with asterisks",
        '{"name": "fn_substitute_string_with_regex", '
        '"parameters": {"source_string": "Programming is fun", '
        '"regex": "a|e|i|o|u", "replacement": "*"}}',
    )

    assert result.parameters == {
        "source_string": "Programming is fun",
        "regex": "a|e|i|o|u",
        "replacement": "*",
    }


def test_parse_normalizes_unquoted_asterisk_word_to_symbol() -> None:
    decoder = ConstrainedDecoder(
        llm=FakeLLM(),
        functions=[
            FunctionSpec(
                name="fn_substitute_string_with_regex",
                parameters={
                    "source_string": "string",
                    "regex": "string",
                    "replacement": "string",
                },
            )
        ],
        vocab={},
    )

    result = decoder._parse_result(
        "Replace all vowels in 'Programming is fun' with asterisks",
        '{"name": "fn_substitute_string_with_regex", '
        '"parameters": {"source_string": "Programming is fun", '
        '"regex": "a|e|i|o|u", "replacement": "asterisk"}}',
    )

    assert result.parameters["replacement"] == "*"


def test_parse_rejects_regex_that_does_not_match_requested_category() -> None:
    decoder = ConstrainedDecoder(
        llm=FakeLLM(),
        functions=[
            FunctionSpec(
                name="fn_substitute_string_with_regex",
                parameters={
                    "source_string": "string",
                    "regex": "string",
                    "replacement": "string",
                },
            )
        ],
        vocab={},
    )

    with pytest.raises(DecodingError, match="not present in the request"):
        decoder._parse_result(
            'Replace all numbers in "Hello 34" with NUMBERS',
            '{"name": "fn_substitute_string_with_regex", '
            '"parameters": {"source_string": "Hello 34", '
            '"regex": "numbers", "replacement": "NUMBERS"}}',
        )


def test_parse_rejects_unrelated_asterisk_replacement() -> None:
    decoder = ConstrainedDecoder(
        llm=FakeLLM(),
        functions=[
            FunctionSpec(
                name="fn_substitute_string_with_regex",
                parameters={
                    "source_string": "string",
                    "regex": "string",
                    "replacement": "string",
                },
            )
        ],
        vocab={},
    )

    with pytest.raises(DecodingError, match="not present in the request"):
        decoder._parse_result(
            "Replace all vowels in 'fun' with asterisks",
            '{"name": "fn_substitute_string_with_regex", '
            '"parameters": {"source_string": "fun", '
            '"regex": "a|e|i|o|u", "replacement": "stars"}}',
        )
