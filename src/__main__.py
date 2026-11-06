"""Command-line entry point: ``uv run python -m src``."""

import argparse
import sys
import time
from typing import Any

from .decoder import ConstrainedDecoder
from .models import DataError, load_functions, load_prompts, save_results
from .vocab import load_vocab

DEFAULT_FUNCTIONS = "data/input/functions_definition.json"
DEFAULT_INPUT = "data/input/function_calling_tests.json"
DEFAULT_OUTPUT = "data/output/function_calling_results.json"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Argument list (defaults to ``sys.argv[1:]``).

    Returns:
        The parsed namespace.
    """
    parser = argparse.ArgumentParser(
        prog="python -m src",
        description="Translate prompts into function calls using "
        "constrained decoding.",
    )
    parser.add_argument(
        "--functions_definition",
        default=DEFAULT_FUNCTIONS,
        help="JSON file describing the available functions",
    )
    parser.add_argument(
        "--input",
        default=DEFAULT_INPUT,
        help="JSON file with the prompts to process",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help="JSON file where the results are written",
    )
    return parser.parse_args(argv)


def load_llm() -> Any:
    """Instantiate the SDK model (Qwen/Qwen3-0.6B by default).

    Raises:
        RuntimeError: If llm_sdk is missing or the model cannot load.
    """
    try:
        from llm_sdk import Small_LLM_Model
    except ImportError:
        raise RuntimeError(
            "Cannot import llm_sdk. Copy the llm_sdk folder next to src/."
        )
    try:
        return Small_LLM_Model()
    except Exception as exc:
        raise RuntimeError(f"Cannot load the language model: {exc}")


def run(args: argparse.Namespace) -> int:
    """Run the full pipeline.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Process exit code (0 on success).
    """
    try:
        definitions = load_functions(args.functions_definition)
        prompts = load_prompts(args.input)
        llm = load_llm()
        vocab = load_vocab(llm.get_path_to_vocab_file())
        decoder = ConstrainedDecoder(
            llm=llm,
            functions=[d.to_spec() for d in definitions],
            vocab=vocab,
        )
    except (DataError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    start = time.time()
    rows: list[dict[str, Any]] = []
    for i, prompt in enumerate(prompts, 1):
        try:
            rows.append(decoder.decode(prompt).model_dump())
        except Exception as exc:  # keep going: one bad prompt is not fatal
            print(f"Warning: prompt {i} skipped: {exc}", file=sys.stderr)
        else:
            print(f"[{i}/{len(prompts)}] {rows[-1]['name']}")
    try:
        save_results(args.output, rows)
    except DataError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(
        f"Wrote {len(rows)}/{len(prompts)} results to {args.output} "
        f"in {time.time() - start:.1f}s"
    )
    return 0


def main() -> int:
    """Run the program, turning any surprise into a clean message."""
    try:
        return run(parse_args())
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Unexpected error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())