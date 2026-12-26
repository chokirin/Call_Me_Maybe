"""Command-line entry point: ``uv run python -m src``."""

import argparse
import sys
import time
from typing import Any

from .constrained_decoder import ConstrainedDecoder
from .models import DataError, load_functions, load_prompts, save_results
from .vocab import load_vocab

DEFAULT_FUNCTIONS = "data/input/functions_definition.json"
DEFAULT_INPUT = "data/input/function_calling_tests.json"
DEFAULT_OUTPUT = "data/output/function_calling_results.json"


def positive_int(value: str) -> int:
    """Parse a positive integer command-line argument."""
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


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
    parser.add_argument(
        "--batch-size",
        type=positive_int,
        default=2,
        help="number of prompts to decode together (default: 2)",
    )
    parser.add_argument(
        "--min-match-margin",
        type=float,
        default=1.0,
        help="minimum Yes-over-No logit margin required to accept a match "
        "(default: 1.0)",
    )
    parser.add_argument(
        "--debug-match-margins",
        action="store_true",
        help="print the match margin for each candidate function",
    )
    return parser.parse_args(argv)


def load_llm() -> Any:
    """Instantiate the SDK model (Qwen/Qwen3-0.6B by default).

    Raises:
        RuntimeError: If llm_sdk is missing or the model cannot load.
    """
    try:
        from llm_sdk import Small_LLM_Model
    except ImportError as exc:
        raise RuntimeError(f"Cannot import llm_sdk: {exc}") from exc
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
            min_match_margin=args.min_match_margin,
            debug_margins=args.debug_match_margins,
        )
    except (DataError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        print(
            "Output not written; any existing file was left unchanged: "
            f"{args.output}",
            file=sys.stderr,
        )
        return 1

    start = time.time()
    rows: list[dict[str, Any]] = []
    for batch_start in range(0, len(prompts), args.batch_size):
        batch = prompts[batch_start: batch_start + args.batch_size]
        results = decoder.decode_batch(batch, batch_size=args.batch_size)
        for offset, result in enumerate(results, 1):
            index = batch_start + offset
            if isinstance(result, Exception):
                print(
                    f"Warning: prompt {index} skipped: {result}",
                    file=sys.stderr,
                )
                continue
            rows.append(result.model_dump())
            print(f"[{index}/{len(prompts)}] {rows[-1]['name']}")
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
