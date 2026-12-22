"""Constrained decoder: the LLM picks tokens, the FSM limits the choices.

At each step the FSM says which tokens keep the output valid. Fixed
text (keys, punctuation, the tail of a function name) is appended
without calling the model; everywhere else the model's logits choose
among the allowed tokens only.
"""

import json
import re
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, PrivateAttr

from .schema_fsm import FSMState, FunctionSpec, SchemaFSM

_NUMBER_LITERAL = re.compile(
    r"(?<![\w.])[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
    r"(?![\w.])"
)


class DecodingError(Exception):
    """Raised when decoding cannot produce a valid function call."""


class FunctionCallResult(BaseModel):
    """One entry of the output file."""

    prompt: str
    name: str
    parameters: dict[str, Any]


@dataclass
class _GenerationItem:
    request: str
    input_ids: list[int]
    state: FSMState
    generated: str = ""
    steps: int = 0
    allowed: list[int] | None = None
    result: str | None = None
    error: Exception | None = None


class ConstrainedDecoder(BaseModel):
    """Turns a natural-language request into a schema-valid call."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    llm: Any  # llm_sdk.Small_LLM_Model (public methods only)
    functions: list[FunctionSpec]
    vocab: dict[int, str]
    max_new_tokens: int = 200

    _fsm: SchemaFSM = PrivateAttr()
    _specs: dict[str, FunctionSpec] = PrivateAttr(default_factory=dict)

    def model_post_init(self, __context: Any) -> None:
        """Build the FSM once; it caches allowed tokens across prompts."""
        self._fsm = SchemaFSM(functions=self.functions)
        self._specs = {f.name: f for f in self.functions}

    def build_prompt(self, request: str) -> str:
        """Describe the functions and the request for the model."""
        lines = [
            "Choose the function that answers the request and extract "
            "its arguments exactly as written in the request.",
            "Choose by the requested operation, not only by matching "
            "argument types. For arithmetic, sum/add/plus means addition, "
            "product/multiply/times means multiplication, "
            "difference/subtract/minus means subtraction, and "
            "quotient/divide/divided by means division.",
            "",
            "Available functions:",
        ]
        for spec in self.functions:
            params = ", ".join(f"{k}: {t}" for k, t in spec.parameters.items())
            lines.append(f"- {spec.name}({params}): {spec.description}")
        lines += ["", f"Request: {request}", "Answer as JSON:", ""]
        return "\n".join(lines)

    def _encode(self, text: str) -> list[int]:
        """Tokenize text with the SDK and return a flat id list."""
        encoded = self.llm.encode(text)
        return [int(token) for row in encoded.tolist() for token in row]

    def _pick(self, ids: list[int], allowed: list[int]) -> int:
        """Return the allowed token with the highest logit."""
        if len(allowed) == 1:
            return allowed[0]
        logits = self.llm.get_logits_from_input_ids(ids)
        return max(allowed, key=lambda token: logits[token])

    def _consume_token(self, item: _GenerationItem, token: int) -> None:
        text = self.vocab[token]
        item.input_ids.append(token)
        item.state = self._fsm.advance(item.state, text)
        item.generated += text
        item.steps += 1
        item.allowed = None

    def _advance_to_choice(self, item: _GenerationItem) -> None:
        """Consume grammar-forced text and single-choice tokens."""
        while not self._fsm.is_done(item.state):
            forced = self._fsm.forced_text(item.state)
            if forced:
                item.input_ids.extend(self._encode(forced))
                item.state = self._fsm.advance(item.state, forced)
                item.generated += forced
                continue
            if item.steps >= self.max_new_tokens:
                raise DecodingError("Token budget exhausted.")
            allowed = self._fsm.allowed_token_ids(item.state, self.vocab)
            if not allowed:
                raise DecodingError("No valid token available.")
            if len(allowed) == 1:
                self._consume_token(item, allowed[0])
                continue
            item.allowed = allowed
            return
        item.result = item.generated

    def _best_tokens_batch(
        self,
        items: list[_GenerationItem],
    ) -> list[int | None]:
        input_ids_batch = [item.input_ids for item in items]
        allowed_batch = [item.allowed or [] for item in items]
        batch_picker = getattr(
            self.llm, "get_best_tokens_from_input_ids_batch", None
        )
        if callable(batch_picker):
            tokens = batch_picker(input_ids_batch, allowed_batch)
            return [
                None if token is None else int(token) for token in tokens
            ]
        return [
            self._pick(item.input_ids, item.allowed)
            if item.allowed
            else None
            for item in items
        ]

    def _generate_group(self, requests: list[str]) -> list[str | Exception]:
        items: list[_GenerationItem] = []
        for request in requests:
            try:
                input_ids = self._encode(self.build_prompt(request))
                item = _GenerationItem(
                    request=request,
                    input_ids=input_ids,
                    state=self._fsm.initial_state(),
                )
            except Exception as exc:
                item = _GenerationItem(
                    request=request,
                    input_ids=[0],
                    state=self._fsm.initial_state(),
                    error=exc,
                )
            items.append(item)

        reset_cache = getattr(self.llm, "reset_cache", None)
        if callable(reset_cache):
            reset_cache()
        try:
            while True:
                for item in items:
                    if item.result is not None or item.error is not None:
                        continue
                    try:
                        self._advance_to_choice(item)
                    except Exception as exc:
                        item.error = exc

                if not any(item.allowed for item in items):
                    break

                try:
                    tokens = self._best_tokens_batch(items)
                    if len(tokens) != len(items):
                        raise RuntimeError(
                            "Batched inference returned an unexpected number "
                            "of tokens."
                        )
                except Exception as exc:
                    for item in items:
                        if item.allowed:
                            item.error = exc
                            item.allowed = None
                    break

                for item, token in zip(items, tokens):
                    if not item.allowed:
                        continue
                    if token is None:
                        item.error = DecodingError(
                            "Inference returned no token for an active prompt."
                        )
                        item.allowed = None
                        continue
                    try:
                        self._consume_token(item, token)
                    except Exception as exc:
                        item.error = exc
                        item.allowed = None
            return [
                item.result
                if item.result is not None
                else item.error
                if item.error is not None
                else DecodingError("Generation ended without a result.")
                for item in items
            ]
        finally:
            if callable(reset_cache):
                reset_cache()

    def generate_json_batch(
        self, requests: list[str], batch_size: int = 2
    ) -> list[str | Exception]:
        """Generate constrained JSON for requests in bounded batches."""
        if batch_size < 1:
            raise ValueError("Batch size must be at least one.")
        results: list[str | Exception] = []
        for start in range(0, len(requests), batch_size):
            results.extend(
                self._generate_group(requests[start: start + batch_size])
            )
        return results

    def generate_json(self, request: str) -> str:
        """Run constrained generation and return the raw JSON text."""
        result = self.generate_json_batch([request], batch_size=1)[0]
        if isinstance(result, Exception):
            raise result
        return result

    def _coerce(self, type_name: str, value: Any) -> Any:
        """Give numbers the exact Python type the schema asks for."""
        if type_name == "number":
            return float(value)
        if type_name == "integer":
            return int(value)
        return value

    @staticmethod
    def _regex_matches_request(
        request: str, source: str, pattern: str
    ) -> bool:
        """Check recognized number or vowel regexes against source text."""
        if re.search(r"\bnumbers?\b", request, re.IGNORECASE):
            expected_pattern = r"[0-9]+"
        elif re.search(r"\bvowels?\b", request, re.IGNORECASE):
            expected_pattern = r"[aeiou]"
        else:
            return False
        expected = [
            match.span()
            for match in re.finditer(expected_pattern, source)
        ]
        if not expected:
            return False
        try:
            actual = [
                match.span() for match in re.finditer(pattern, source)
            ]
        except re.error:
            return False
        return actual == expected

    def _validate_grounding(
        self, request: str, spec: FunctionSpec, parameters: dict[str, Any]
    ) -> dict[str, Any]:
        """Ground arguments and remove extraneous edge spaces."""
        number_mentions = Counter(
            Decimal(match.group())
            for match in _NUMBER_LITERAL.finditer(request)
        )
        grounded: dict[str, Any] = {}
        for key, value in parameters.items():
            type_name = spec.parameters[key]
            if type_name in ("number", "integer"):
                if type(value) not in (int, float):
                    raise DecodingError(
                        f"Parameter {key!r} is not a numeric literal."
                    )
                number = Decimal(str(value))
                if not number.is_finite() or number_mentions[number] == 0:
                    raise DecodingError(
                        f"Parameter {key!r} value {value!r} is not present "
                        "in the request."
                    )
                number_mentions[number] -= 1
                grounded[key] = value
            elif type_name == "string":
                if not isinstance(value, str):
                    raise DecodingError(
                        f"Parameter {key!r} value {value!r} is not present "
                        "in the request."
                    )
                stripped = value.strip()
                quoted_value = any(
                    f"{quote}{value}{quote}" in request
                    for quote in ("'", '"', "`")
                )
                if (
                    value != stripped
                    and stripped
                    and stripped in request
                    and not quoted_value
                ):
                    value = stripped
                regex_category_requested = (
                    key == "regex"
                    and re.search(
                        r"\b(?:numbers?|vowels?)\b",
                        request,
                        re.IGNORECASE,
                    )
                    is not None
                )
                requests_asterisks = (
                    key == "replacement"
                    and re.search(
                        r"\basterisks?\b", request, re.IGNORECASE
                    )
                    is not None
                )
                if regex_category_requested:
                    source = parameters.get("source_string")
                    grounded_in_request = (
                        isinstance(source, str)
                        and source in request
                        and self._regex_matches_request(
                            request, source, value
                        )
                    )
                elif requests_asterisks:
                    if (
                        value.casefold() in ("asterisk", "asterisks")
                        and not quoted_value
                    ):
                        value = "*"
                    grounded_in_request = value == "*" or (
                        value.casefold() in ("asterisk", "asterisks")
                        and quoted_value
                    )
                else:
                    grounded_in_request = value in request
                explicitly_empty = any(
                    f"{quote}{quote}" in request
                    for quote in ("'", '"', "`")
                )
                if (
                    not grounded_in_request
                    or (not value and not explicitly_empty)
                ):
                    raise DecodingError(
                        f"Parameter {key!r} value {value!r} is not present "
                        "in the request."
                    )
                grounded[key] = value
            elif type_name == "boolean":
                literal = "true" if value is True else "false"
                if type(value) is not bool or not re.search(
                    rf"\b{literal}\b", request, re.IGNORECASE
                ):
                    raise DecodingError(
                        f"Parameter {key!r} value {value!r} is not present "
                        "in the request."
                    )
            elif type_name == "null":
                if value is not None or not re.search(
                    r"\b(?:null|none)\b", request, re.IGNORECASE
                ):
                    raise DecodingError(
                        f"Parameter {key!r} null value is not present "
                        "in the request."
                    )
                grounded[key] = value
        return grounded

    def _parse_result(self, request: str, raw: str) -> FunctionCallResult:
        try:
            data = json.loads(raw)
            name = data["name"]
            spec = self._specs[name]
            grounded_parameters = self._validate_grounding(
                request, spec, data["parameters"]
            )
            params = {
                key: self._coerce(spec.parameters[key], val)
                for key, val in grounded_parameters.items()
            }
        except (ValueError, KeyError, TypeError) as exc:
            raise DecodingError(f"Invalid generated output: {exc!r}")
        return FunctionCallResult(
            prompt=request, name=name, parameters=params
        )

    def decode_batch(
        self, requests: list[str], batch_size: int = 2
    ) -> list[FunctionCallResult | Exception]:
        """Generate and validate calls while preserving per-prompt errors."""
        generated = self.generate_json_batch(requests, batch_size)
        results: list[FunctionCallResult | Exception] = []
        for request, raw in zip(requests, generated):
            if isinstance(raw, Exception):
                results.append(raw)
                continue
            try:
                results.append(self._parse_result(request, raw))
            except Exception as exc:
                results.append(exc)
        return results

    def decode(self, request: str) -> FunctionCallResult:
        """Produce one validated function call."""
        result = self.decode_batch([request], batch_size=1)[0]
        if isinstance(result, Exception):
            raise result
        return result
