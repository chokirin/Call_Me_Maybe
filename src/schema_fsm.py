"""Character-level finite state machine for schema-constrained decoding.

The machine describes every valid output of the form::

    {"name": "<fn>", "parameters": {"<p1>": <v1>, "<p2>": <v2>}}

It is built from a list of *segments* (fixed text, a choice between
strings, a number, a JSON string). Given the current state and the text
of a candidate token, it tells whether that token keeps the output valid.
The decoder uses this to mask logits (invalid tokens -> -inf).

Notes:
    * ``vocab`` maps token id -> decoded text (byte-level markers such
      as ``Ġ`` already converted to real characters, special tokens
      removed). Normalising the vocabulary is the caller's job.
    * An instance caches allowed-token lists per state, so use one
      instance per vocabulary.
"""

import json
from abc import abstractmethod
from typing import Any

from pydantic import BaseModel, ConfigDict, PrivateAttr

SegState = tuple[str, int]

_DIGITS = "0123456789"
_HEX = "0123456789abcdefABCDEF"
_NAME_INDEX = 1  # position of the function-name segment


class Segment(BaseModel):
    """One piece of the output grammar, consumed character by character."""

    model_config = ConfigDict(frozen=True)

    @abstractmethod
    def initial(self) -> SegState:
        """Return the state before any character is consumed."""

    @abstractmethod
    def advance(self, state: SegState, ch: str) -> SegState | None:
        """Consume one character.

        Args:
            state: Current segment state.
            ch: A single character.

        Returns:
            The new state, or None if ``ch`` is not allowed here.
        """

    @abstractmethod
    def is_final(self, state: SegState) -> bool:
        """Return True if the segment may legally end in this state."""


class LiteralSegment(Segment):
    """Fixed text that must appear exactly (keys, punctuation)."""

    text: str

    def initial(self) -> SegState:
        """Return the start state (position 0)."""
        return ("", 0)

    def advance(self, state: SegState, ch: str) -> SegState | None:
        """Accept ``ch`` only if it is the next expected character."""
        pos = state[1]
        if pos < len(self.text) and self.text[pos] == ch:
            return ("", pos + 1)
        return None

    def is_final(self, state: SegState) -> bool:
        """Return True once the whole text has been consumed."""
        return state[1] == len(self.text)

    def remaining(self, state: SegState) -> str:
        """Return the part of the text not yet consumed."""
        return self.text[state[1]:]


class ChoiceSegment(Segment):
    """Exactly one string out of a fixed set (function names, booleans)."""

    options: tuple[str, ...]

    def initial(self) -> SegState:
        """Return the empty-prefix state."""
        return ("", 0)

    def advance(self, state: SegState, ch: str) -> SegState | None:
        """Accept ``ch`` if the prefix still matches some option."""
        prefix = state[0] + ch
        if any(opt.startswith(prefix) for opt in self.options):
            return (prefix, 0)
        return None

    def is_final(self, state: SegState) -> bool:
        """Return True if the prefix is exactly one of the options."""
        return state[0] in self.options

    def completions(self, state: SegState) -> list[str]:
        """Return the options that still match the current prefix."""
        return [o for o in self.options if o.startswith(state[0])]


class NumberSegment(Segment):
    """A JSON number (or integer when ``integer_only`` is set)."""

    integer_only: bool = False

    def initial(self) -> SegState:
        """Return the start state."""
        return ("start", 0)

    def advance(self, state: SegState, ch: str) -> SegState | None:
        """Follow the JSON number grammar, one character at a time."""
        nxt = self._next_phase(state[0], ch)
        return None if nxt is None else (nxt, 0)

    def is_final(self, state: SegState) -> bool:
        """Return True in states where a complete number was read."""
        return state[0] in ("zero", "int", "frac", "exp")

    def _next_phase(self, phase: str, ch: str) -> str | None:
        """Return the next grammar phase for ``ch``, or None."""
        digit = ch in _DIGITS
        nonzero = digit and ch != "0"
        if phase == "start":
            if ch == "-":
                return "sign"
            if ch == "0":
                return "zero"
            if nonzero:
                return "int"
        elif phase == "sign":
            if ch == "0":
                return "zero"
            if nonzero:
                return "int"
        elif phase in ("zero", "int"):
            if phase == "int" and digit:
                return "int"
            if not self.integer_only:
                if ch == ".":
                    return "dot"
                if ch in "eE":
                    return "e"
        elif phase == "dot":
            if digit:
                return "frac"
        elif phase == "frac":
            if digit:
                return "frac"
            if ch in "eE":
                return "e"
        elif phase == "e":
            if ch in "+-":
                return "esign"
            if digit:
                return "exp"
        elif phase in ("esign", "exp"):
            if digit:
                return "exp"
        return None


class StringSegment(Segment):
    """JSON string contents up to and including the closing quote.

    The opening quote belongs to the preceding literal segment.
    """

    def initial(self) -> SegState:
        """Return the 'inside the string' state."""
        return ("body", 0)

    def advance(self, state: SegState, ch: str) -> SegState | None:
        """Handle escapes, control characters and the closing quote."""
        phase, count = state
        if phase == "body":
            if ch == '"':
                return ("done", 0)
            if ch == "\\":
                return ("esc", 0)
            if ord(ch) < 0x20:
                return None
            return ("body", 0)
        if phase == "esc":
            if ch == "u":
                return ("u", 0)
            if ch in '"\\/bfnrt':
                return ("body", 0)
            return None
        if phase == "u":
            if ch in _HEX:
                return ("body", 0) if count == 3 else ("u", count + 1)
        return None

    def is_final(self, state: SegState) -> bool:
        """Return True once the closing quote has been consumed."""
        return state[0] == "done"


class FunctionSpec(BaseModel):
    """A function name and the ordered type of each parameter."""

    name: str
    parameters: dict[str, str]
    description: str = ""

    @classmethod
    def from_definition(cls, raw: dict[str, Any]) -> "FunctionSpec":
        """Build a spec from one entry of functions_definition.json.

        Args:
            raw: Dict with a ``name`` and a ``parameters`` mapping of
                ``{param: {"type": "<type>"}}``.

        Returns:
            The parsed FunctionSpec.

        Raises:
            ValueError: If the entry is malformed.
        """
        try:
            params = {
                key: str(val["type"])
                for key, val in raw.get("parameters", {}).items()
            }
            return cls(
                name=raw["name"],
                parameters=params,
                description=str(raw.get("description", "")),
            )
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"Malformed function definition: {exc!r}")


def value_segment(type_name: str) -> Segment:
    """Return the grammar segment for a JSON schema type name.

    Args:
        type_name: One of number, integer, string, boolean, null.

    Returns:
        The matching segment.

    Raises:
        ValueError: If the type is not supported.
    """
    if type_name == "number":
        return NumberSegment()
    if type_name == "integer":
        return NumberSegment(integer_only=True)
    if type_name == "string":
        return StringSegment()
    if type_name == "boolean":
        return ChoiceSegment(options=("true", "false"))
    if type_name == "null":
        return ChoiceSegment(options=("null",))
    raise ValueError(f"Unsupported parameter type: {type_name!r}")


class FSMState(BaseModel):
    """Immutable, hashable position in the grammar."""

    model_config = ConfigDict(frozen=True)

    index: int
    seg_state: SegState
    name: str | None = None


class SchemaFSM(BaseModel):
    """FSM over all valid function-call outputs for a set of functions."""

    functions: list[FunctionSpec]

    _head: list[Segment] = PrivateAttr(default_factory=list)
    _tails: dict[str, list[Segment]] = PrivateAttr(default_factory=dict)
    _cache: dict[FSMState, list[int]] = PrivateAttr(default_factory=dict)

    def model_post_init(self, __context: Any) -> None:
        """Pre-build the segment lists for every function."""
        if not self.functions:
            raise ValueError("At least one function is required.")
        names = tuple(f.name for f in self.functions)
        if len(set(names)) != len(names):
            raise ValueError("Duplicate function names.")
        self._head = [
            LiteralSegment(text='{"name": "'),
            ChoiceSegment(options=names),
        ]
        for spec in self.functions:
            self._tails[spec.name] = self._head + self._tail(spec)

    @staticmethod
    def _tail(spec: FunctionSpec) -> list[Segment]:
        """Build the segments that follow the function name."""
        if not spec.parameters:
            return [LiteralSegment(text='", "parameters": {}}')]
        parts: list[Segment] = []
        for i, (pname, ptype) in enumerate(spec.parameters.items()):
            lead = '", "parameters": {' if i == 0 else ", "
            quote = '"' if ptype == "string" else ""
            key = f"{lead}{json.dumps(pname)}: {quote}"
            parts.append(LiteralSegment(text=key))
            parts.append(value_segment(ptype))
        parts.append(LiteralSegment(text="}}"))
        return parts

    def _segments(self, name: str | None) -> list[Segment]:
        """Return the segment list for a (possibly unknown) function."""
        return self._head if name is None else self._tails[name]

    def initial_state(self) -> FSMState:
        """Return the state before anything has been generated."""
        return FSMState(index=0, seg_state=self._head[0].initial())

    def _advance_char(self, state: FSMState, ch: str) -> FSMState | None:
        """Consume one character, crossing segment boundaries if needed."""
        seg = self._segments(state.name)[state.index]
        nxt = seg.advance(state.seg_state, ch)
        if nxt is not None:
            return FSMState(
                index=state.index, seg_state=nxt, name=state.name
            )
        if not seg.is_final(state.seg_state):
            return None
        name = state.name
        if name is None and state.index == _NAME_INDEX:
            name = state.seg_state[0]  # the name is now fully chosen
        segs = self._segments(name)
        index = state.index + 1
        if index >= len(segs):
            return None
        moved = FSMState(
            index=index, seg_state=segs[index].initial(), name=name
        )
        return self._advance_char(moved, ch)

    def try_advance(self, state: FSMState, text: str) -> FSMState | None:
        """Consume a whole token's text.

        Args:
            state: Current state.
            text: Decoded text of a candidate token.

        Returns:
            The resulting state, or None if the token is not allowed.
        """
        if not text:
            return None
        current = state
        for ch in text:
            nxt = self._advance_char(current, ch)
            if nxt is None:
                return None
            current = nxt
        return current

    def advance(self, state: FSMState, text: str) -> FSMState:
        """Like ``try_advance`` but raises on an invalid token.

        Raises:
            ValueError: If ``text`` is not allowed in ``state``.
        """
        nxt = self.try_advance(state, text)
        if nxt is None:
            raise ValueError(f"Text {text!r} not allowed in this state.")
        return nxt

    def allowed_token_ids(
        self, state: FSMState, vocab: dict[int, str]
    ) -> list[int]:
        """Return the ids of all tokens allowed in ``state`` (cached)."""
        cached = self._cache.get(state)
        if cached is not None:
            return cached
        allowed = [
            tid
            for tid, text in vocab.items()
            if text and self.try_advance(state, text) is not None
        ]
        self._cache[state] = allowed
        return allowed

    def forced_text(self, state: FSMState) -> str | None:
        """Return text that is the only valid continuation, if any.

        When this is not None the decoder can append it without calling
        the model (fixed keys, punctuation, the end of a name or of
        ``true``/``false``).
        """
        seg = self._segments(state.name)[state.index]
        if isinstance(seg, LiteralSegment):
            return seg.remaining(state.seg_state) or None
        if isinstance(seg, ChoiceSegment):
            rest = seg.completions(state.seg_state)
            if len(rest) == 1 and rest[0] != state.seg_state[0]:
                return rest[0][len(state.seg_state[0]):]
        return None

    def is_done(self, state: FSMState) -> bool:
        """Return True when a complete output has been produced."""
        if state.name is None:
            return False
        segs = self._segments(state.name)
        return state.index == len(segs) - 1 and segs[
            state.index
        ].is_final(state.seg_state)
