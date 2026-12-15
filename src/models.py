"""Pydantic models and safe JSON file I/O for the project's data files."""

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError, field_validator

from .schema_fsm import FunctionSpec

SUPPORTED_TYPES = ("number", "integer", "string", "boolean", "null")


class DataError(Exception):
    """Raised for missing, unreadable or malformed data files."""


class ParameterDefinition(BaseModel):
    """Type information for one function parameter."""

    type: str

    @field_validator("type")
    @classmethod
    def check_type(cls, value: str) -> str:
        """Reject parameter types the decoder cannot constrain."""
        if value not in SUPPORTED_TYPES:
            raise ValueError(
                f"unsupported type {value!r} "
                f"(supported: {', '.join(SUPPORTED_TYPES)})"
            )
        return value


class ReturnDefinition(BaseModel):
    """Return type of a function (informational)."""

    type: str


class FunctionDefinition(BaseModel):
    """One entry of functions_definition.json."""

    name: str
    description: str = ""
    parameters: dict[str, ParameterDefinition] = Field(default_factory=dict)
    returns: ReturnDefinition | None = None

    def to_spec(self) -> FunctionSpec:
        """Convert to the lightweight spec used by the FSM."""
        return FunctionSpec(
            name=self.name,
            description=self.description,
            parameters={k: v.type for k, v in self.parameters.items()},
        )


class PromptItem(BaseModel):
    """One test prompt."""

    prompt: str


def _read_json(path: str) -> Any:
    """Read and parse a JSON file, converting failures to DataError."""
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError:
        raise DataError(f"File not found: {path}")
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise DataError(f"Invalid JSON in {path}: {exc}")
    except OSError as exc:
        raise DataError(f"Cannot read {path}: {exc}")


def load_functions(path: str) -> list[FunctionDefinition]:
    """Load and validate the function definitions.

    Args:
        path: Path to functions_definition.json.

    Returns:
        The validated definitions (at least one).

    Raises:
        DataError: If the file is missing, invalid or malformed.
    """
    raw = _read_json(path)
    if not isinstance(raw, list) or not raw:
        raise DataError(f"{path} must contain a non-empty JSON array.")
    try:
        return [FunctionDefinition.model_validate(item) for item in raw]
    except ValidationError as exc:
        raise DataError(f"Bad function definition in {path}: {exc}")


def load_prompts(path: str) -> list[str]:
    """Load the test prompts.

    Accepts a JSON array of objects with a ``prompt`` key, or of plain
    strings.

    Args:
        path: Path to the input file.

    Returns:
        The prompts, in file order.

    Raises:
        DataError: If the file is missing, invalid or malformed.
    """
    raw = _read_json(path)
    if not isinstance(raw, list):
        raise DataError(f"{path} must contain a JSON array.")
    prompts: list[str] = []
    for i, item in enumerate(raw):
        try:
            if isinstance(item, str):
                prompts.append(item)
            else:
                prompts.append(PromptItem.model_validate(item).prompt)
        except ValidationError:
            raise DataError(f"Entry {i} of {path} has no valid 'prompt'.")
    return prompts


def save_results(path: str, rows: list[dict[str, Any]]) -> None:
    """Write the results as a JSON array, creating folders as needed.

    Raises:
        DataError: If the file cannot be written.
    """
    try:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "w", encoding="utf-8") as handle:
            json.dump(
                rows, handle, indent=2, ensure_ascii=False, allow_nan=False
            )
            handle.write("\n")
    except (OSError, ValueError) as exc:
        raise DataError(f"Cannot write {path}: {exc}")
