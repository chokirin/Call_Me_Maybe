"""Constrained decoder: the LLM picks tokens, the FSM limits the choices.

At each step the FSM says which tokens keep the output valid. Fixed
text (keys, punctuation, the tail of a function name) is appended
without calling the model; everywhere else the model's logits choose
among the allowed tokens only.
"""

import json
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, PrivateAttr

from schema_fsm import FunctionSpec, SchemaFSM


class DecodingError(Exception):
    """Raised when decoding cannot produce a valid function call."""


class FunctionCallResult(BaseModel):
    """One entry of the output file."""

    prompt: str
    name: str
    parameters: dict[str, Any]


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
        out = self.llm.encode(text)
        return [int(t) for t in out.flatten().tolist()]

    def _pick(self, ids: list[int], allowed: list[int]) -> int:
        """Return the allowed token with the highest logit."""
        if len(allowed) == 1:
            return allowed[0]
        logits = np.asarray(
            self.llm.get_logits_from_input_ids(ids), dtype=float
        )
        idx = np.asarray(allowed)
        return int(idx[int(np.argmax(logits[idx]))])

    def generate_json(self, request: str) -> str:
        """Run constrained generation and return the raw JSON text.

        Raises:
            DecodingError: On a dead end or when the budget runs out.
        """
        fsm = self._fsm
        ids = self._encode(self.build_prompt(request))
        state = fsm.initial_state()
        generated = ""
        steps = 0
        while not fsm.is_done(state):
            forced = fsm.forced_text(state)
            if forced:
                ids.extend(self._encode(forced))
                state = fsm.advance(state, forced)
                generated += forced
                continue
            if steps >= self.max_new_tokens:
                raise DecodingError("Token budget exhausted.")
            allowed = fsm.allowed_token_ids(state, self.vocab)
            if not allowed:
                raise DecodingError("No valid token available.")
            token = self._pick(ids, allowed)
            text = self.vocab[token]
            ids.append(token)
            state = fsm.advance(state, text)
            generated += text
            steps += 1
        return generated

    def _coerce(self, type_name: str, value: Any) -> Any:
        """Give numbers the exact Python type the schema asks for."""
        if type_name == "number":
            return float(value)
        if type_name == "integer":
            return int(value)
        return value

    def decode(self, request: str) -> FunctionCallResult:
        """Produce the function call for one natural-language request.

        Args:
            request: The user's prompt.

        Returns:
            A validated FunctionCallResult.

        Raises:
            DecodingError: If generation or parsing fails.
        """
        raw = self.generate_json(request)
        try:
            data = json.loads(raw)
            name = data["name"]
            spec = self._specs[name]
            params = {
                key: self._coerce(spec.parameters[key], val)
                for key, val in data["parameters"].items()
            }
        except (ValueError, KeyError, TypeError) as exc:
            raise DecodingError(f"Invalid generated output: {exc!r}")
        return FunctionCallResult(
            prompt=request, name=name, parameters=params
        )