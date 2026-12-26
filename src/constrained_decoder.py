"""Constrained decoder: the LLM picks tokens, the FSM limits the choices.

At each step the FSM says which tokens keep the output valid. Fixed
text (keys, punctuation, the tail of a function name) is appended
without calling the model; everywhere else the model's logits choose
among the allowed tokens only.
"""
import json
import math
import re
import sys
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


def _log_sum_exp(values: list[float]) -> float:
    """Return log(sum(exp(v))) without overflow."""
    top = max(values)
    return top + math.log(sum(math.exp(v - top) for v in values))


def _log_prob(logits: list[float], token_id: int) -> float:
    """Compute numerically stable log-softmax probability for token_id."""
    return logits[token_id] - _log_sum_exp(logits)


class ConstrainedDecoder(BaseModel):
    """Turns a natural-language request into a schema-valid call.

    After the function name is chosen, the model is asked a Yes/No
    question: "does this function do what the request asks?". If the
    Yes-minus-No score is below ``min_match_margin`` the request is
    rejected with a DecodingError instead of calling the wrong function.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    llm: Any  # llm_sdk.Small_LLM_Model (public methods only)
    functions: list[FunctionSpec]
    vocab: dict[int, str]
    max_new_tokens: int = 200
    min_match_margin: float = 0.0
    debug_margins: bool = False

    _fsm: SchemaFSM = PrivateAttr()
    _specs: dict[str, FunctionSpec] = PrivateAttr(default_factory=dict)
    _yes_ids: list[int] = PrivateAttr(default_factory=list)
    _no_ids: list[int] = PrivateAttr(default_factory=list)

    def model_post_init(self, __context: Any) -> None:
        """Build the FSM once and find the Yes/No answer tokens."""
        self._fsm = SchemaFSM(functions=self.functions)
        self._specs = {f.name: f for f in self.functions}
        yes = self._first_token_ids(("Yes", " Yes", "yes", " yes"))
        no = self._first_token_ids(("No", " No", "no", " no"))
        shared = set(yes) & set(no)
        self._yes_ids = [t for t in yes if t not in shared]
        self._no_ids = [t for t in no if t not in shared]
        if not self._yes_ids or not self._no_ids:
            raise ValueError("Cannot find distinct Yes/No tokens.")

    @staticmethod
    def _params_text(spec: FunctionSpec) -> str:
        """Return 'a: number, b: number' for a function."""
        return ", ".join(f"{k}: {t}" for k, t in spec.parameters.items())

    def build_prompt(self, request: str) -> str:
        """Describe the available functions and the request for the model."""
        lines = [
            "Select the single best matching function for the request and "
            "extract its arguments strictly matching the parameter types.",
            "",
            "Available functions:",
        ]
        for spec in self.functions:
            params = self._params_text(spec)
            lines.append(f"- {spec.description} -> {spec.name}({params})")
        lines += ["", f"Request: {request}", "Answer as JSON:", ""]
        return "\n".join(lines)

    def _encode(self, text: str) -> list[int]:
        """Tokenize text with the SDK and return a flat id list."""
        encoded = self.llm.encode(text)
        return [int(token) for row in encoded.tolist() for token in row]

    def _first_token_ids(self, words: tuple[str, ...]) -> list[int]:
        """Return the distinct first token id of each word."""
        found: list[int] = []
        for word in words:
            ids = self._encode(word)
            if ids and ids[0] not in found:
                found.append(ids[0])
        return found

    def _pick(self, ids: list[int], allowed: list[int]) -> int:
        """Return the allowed token with the highest logit."""
        if len(allowed) == 1:
            return allowed[0]
        logits = self.llm.get_logits_from_input_ids(ids)
        return max(allowed, key=lambda token: logits[token])

    def _select_best_function(self, item: _GenerationItem) -> str:
        """Score every function name in full and return the best one."""
        best_name = self.functions[0].name
        best_score = -math.inf

        for fn in self.functions:
            candidate_ids = self._encode(fn.name + '"')
            cur_ids = list(item.input_ids)
            total_log_prob = 0.0

            for tid in candidate_ids:
                logits = self.llm.get_logits_from_input_ids(cur_ids)
                total_log_prob += _log_prob(logits, tid)
                cur_ids.append(tid)

            score = total_log_prob / len(candidate_ids)
            if score > best_score:
                best_score = score
                best_name = fn.name
        return best_name

    def _match_margin(self, request: str, name: str) -> float:
        """Ask the model whether ``name`` does what the request asks.

        Returns:
            log P(Yes) - log P(No) over the answer tokens; positive means
            the model believes the function fits the request.
        """
        spec = self._specs[name]
        prompt = "\n".join(
            [
                "Decide whether a function can do what a request asks.",
                "",
                f"Function: {name}({self._params_text(spec)})",
                f"Description: {spec.description}",
                f"Request: {request}",
                "",
                "Does this function perform exactly the operation the "
                "request asks for? Answer Yes or No.",
                "Answer:",
            ]
        )
        logits = self.llm.get_logits_from_input_ids(self._encode(prompt))
        yes = _log_sum_exp([logits[t] for t in self._yes_ids])
        no = _log_sum_exp([logits[t] for t in self._no_ids])
        return yes - no

    def _verify_match(self, item: _GenerationItem, name: str) -> None:
        """Reject the request if the chosen function does not fit it.

        Raises:
            DecodingError: If the Yes/No margin is below the threshold.
        """
        margin = self._match_margin(item.request, name)
        if self.debug_margins:
            print(
                f"[match] {name} margin={margin:+.2f} "
                f"request={item.request!r}",
                file=sys.stderr,
            )
        if margin < self.min_match_margin:
            raise DecodingError(
                "No available function matches this request "
                f"(closest: {name!r}, match score {margin:+.2f})."
            )

    def _consume_token(self, item: _GenerationItem, token: int) -> None:
        text = self.vocab[token]
        item.input_ids.append(token)
        item.state = self._fsm.advance(item.state, text)
        item.generated += text
        item.steps += 1
        item.allowed = None

    def _advance_to_choice(self, item: _GenerationItem) -> None:
        """Consume forced text, check the name, take sole options."""
        while not self._fsm.is_done(item.state):
            # Score whole function names (avoids first-token bias), then
            # check with a Yes/No question that the function really fits.
            if (
                item.state.name is None
                and item.state.index == 1
                and item.state.seg_state == ("", 0)
            ):
                chosen = self._select_best_function(item)
                self._verify_match(item, chosen)
                item.input_ids.extend(self._encode(chosen))
                item.state = self._fsm.advance(item.state, chosen)
                item.generated += chosen
                item.steps += 1
                continue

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

    @staticmethod
    def _path_literals(request: str) -> list[str]:
        """Extract absolute Unix and Windows paths exactly as requested."""
        matches = re.findall(
            r"""(?:[A-Za-z]:[\\/]|/)[^\s"'`<>]+""",
            request,
        )
        return [path.rstrip(".,;:!?") for path in matches]

    @staticmethod
    def _requested_template(request: str) -> str | None:
        """Return template text explicitly introduced by its input label."""
        match = re.fullmatch(
            r"\s*Format template:\s*(.*?)\s*",
            request,
            re.IGNORECASE | re.DOTALL,
        )
        return match.group(1) if match is not None else None

    def _validate_parameters(
        self,
        request: str,
        spec: FunctionSpec,
        parameters: dict[str, Any],
    ) -> dict[str, Any]:
        """Check schema types and that numeric arguments are in the request."""
        if not isinstance(parameters, dict):
            raise DecodingError("Parameters must be a JSON object.")

        missing = set(spec.parameters.keys()) - set(parameters.keys())
        extra = set(parameters.keys()) - set(spec.parameters.keys())
        if missing or extra:
            raise DecodingError(
                f"Parameter mismatch (missing={sorted(missing)}, "
                f"extra={sorted(extra)})."
            )

        number_mentions = Counter(
            Decimal(match.group())
            for match in _NUMBER_LITERAL.finditer(request)
        )

        validated: dict[str, Any] = {}
        for key, type_name in spec.parameters.items():
            value = parameters[key]
            if type_name == "string":
                if not isinstance(value, str):
                    raise DecodingError(f"{key!r} must be a string.")
                if key == "template":
                    requested_template = self._requested_template(request)
                    if requested_template is not None:
                        value = requested_template
                elif key == "path":
                    requested_paths = self._path_literals(request)
                    if requested_paths and value not in requested_paths:
                        without_root_slash = next(
                            (
                                path
                                for path in requested_paths
                                if path.startswith("/")
                                and value == path[1:]
                            ),
                            None,
                        )
                        if without_root_slash is None:
                            raise DecodingError(
                                f"Parameter {key!r} value {value!r} does "
                                "not match a path in the request."
                            )
                        value = without_root_slash
                if value not in request:
                    raise DecodingError(
                        f"Parameter {key!r} value {value!r} is not present "
                        "in the request."
                    )
            elif type_name in ("integer", "number"):
                if type_name == "integer" and type(value) is not int:
                    raise DecodingError(f"{key!r} must be an integer.")
                if type_name == "number" and type(value) not in (int, float):
                    raise DecodingError(f"{key!r} must be a number.")
                number = Decimal(str(value))
                if not number.is_finite() or number_mentions[number] == 0:
                    raise DecodingError(
                        f"Parameter {key!r} value is not present in the "
                        "request."
                    )
                number_mentions[number] -= 1
                if type_name == "number":
                    value = float(value)
            elif type_name == "boolean":
                if type(value) is not bool:
                    raise DecodingError(f"{key!r} must be a boolean.")
            elif type_name == "null":
                if value is not None:
                    raise DecodingError(f"{key!r} must be null.")
            else:
                raise DecodingError(
                    f"Unsupported type {type_name!r} for {key!r}."
                )
            validated[key] = value
        return validated

    def _parse_result(self, request: str, raw: str) -> FunctionCallResult:
        try:
            data = json.loads(raw)
            name = data["name"]
            spec = self._specs[name]
            params = self._validate_parameters(
                request, spec, data["parameters"]
            )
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
