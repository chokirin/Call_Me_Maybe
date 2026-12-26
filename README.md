*Created as part of the 42 curriculum by xinzhang*

# Call Me Maybe

> Function calling with a small language model, made reliable by constrained decoding.

## Overview

Given a natural-language request and a list of available functions, the program uses Qwen/Qwen3-0.6B to choose a function and generate its arguments as JSON. For example:

```json
{
  "prompt": "What is the sum of 2 and 3?",
  "name": "fn_add_numbers",
  "parameters": {
    "a": 2.0,
    "b": 3.0
  }
}
```

Small models can produce invalid JSON when prompted normally. Instead, this program uses **constrained decoding**: at each generation step, it prevents the model from choosing tokens that would violate the JSON structure or function schema. The model still decides which function fits the request and what values to use, but its output is guaranteed to follow the required format.

## Features

- Produces parseable, schema-compliant JSON by construction.
- Selects functions using the model's logits, not keyword matching or heuristics.
- Supports `number`, `integer`, `string`, `boolean`, and `null` parameters.
- Handles missing files, invalid JSON, malformed definitions, and individual prompt failures.
- Uses Pydantic models and type hints; passes the project's Flake8 and mypy checks.

## Project structure

```text
.
├── Makefile
├── pyproject.toml
├── .flake8
├── README.md
├── llm_sdk/              # Provided wrapper around the model
├── data/
│   └── input/            # Function definitions and test prompts
│   └── output/           # Generated function-call results (not committed)
└── src/
    ├── __init__.py
    ├── __main__.py       # CLI entry point and orchestration
    ├── models.py         # Pydantic models and safe JSON loading/saving
    ├── vocab.py          # Converts token IDs to real text
    ├── schema_fsm.py     # Determines which tokens are allowed
    └── constrained_decoder.py
```

## Setup and usage

### Requirements

- Python 3.10+
- [uv](https://docs.astral.sh/uv/)
- The `llm_sdk` folder placed next to `src/`

NumPy is declared as a runtime dependency and installed by `uv sync`. The application interacts with the model through the provided `Small_LLM_Model` SDK, which uses PyTorch internally. The project pins this internal runtime to its CUDA 12.6 build so older NVIDIA GPUs, such as the MX250, can use CUDA. Revisit this pin when targeting newer GPU architectures.

### Make targets

```bash
make install     # Create the virtual environment and install dependencies

#export UV_PROJECT_ENVIRONMENT=/goinfre/xinzhang/callmemaybe-venv

uv sync
make run
make run         # Run with the default input and output paths
make debug       # Run under pdb
make lint        # Run Flake8 and mypy with the required flags
make lint-strict # Run Flake8 and mypy --strict
make clean       # Remove __pycache__, .mypy_cache, and similar files
```

### Run directly

```bash
uv sync
uv run python -m src \
  [--functions_definition <file>] \
  [--input <file>] \
  [--output <file>] \
  [--batch-size N] \
  [--min-match-margin VALUE] \
  [--debug-match-margins]
```

| Option | Default |
| --- | --- |
| `--functions_definition` | `data/input/functions_definition.json` |
| `--input` | `data/input/function_calling_tests.json` |
| `--output` | `data/output/function_calling_results.json` |
| `--batch-size` | `2` (prompts decoded together; lower to `1` if memory is tight) |
| `--min-match-margin` | `1.0` (minimum Yes-over-No logit margin; increase to reject more uncertain matches) |
| `--debug-match-margins` | Off (print each candidate's match margin to stderr) |

Requests are rejected as no-match when the model does not clearly prefer
`Yes` for the selected function. Incomplete, ambiguous, or unrelated prompts
should be rejected; this is still a model-based confidence check, so tune the
margin against representative prompts. For example, use
`--debug-match-margins` to inspect scores and raise `--min-match-margin` when
unmatched prompts are still accepted.

The output folder is created if it does not exist. Setup errors are reported as a one-line message on stderr with exit code 1. If an individual prompt cannot be decoded, it is skipped with a warning and the remaining prompts are processed.

### Example

```bash
uv run python -m src

uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calling_results.json
```

Example console output:

```text
[1/2] fn_add_numbers
[2/2] fn_reverse_string
Wrote 2/2 results to data/output/function_calling_results.json in 12.3s
```

Example result file:

```json
[
  {
    "prompt": "What is the sum of 2 and 3?",
    "name": "fn_add_numbers",
    "parameters": {
      "a": 2.0,
      "b": 3.0
    }
  },
  {
    "prompt": "Reverse the string 'hello'",
    "name": "fn_reverse_string",
    "parameters": {
      "s": "hello"
    }
  }
]
```

## How constrained decoding works

### Choosing valid tokens

At each step, a language model assigns a score (logit) to every token in its vocabulary. Normally, the highest-scoring token is chosen. Here, the program sets the scores of invalid tokens to negative infinity (`-∞`) before selecting the highest-scoring remaining token. This is greedy decoding: the model chooses among valid options, and the generated text follows the required format.

### Output grammar

The generated function call has this shape:

```json
{
  "name": "<function>",
  "parameters": {
    "<p1>": "<value1>",
    "<p2>": "<value2>"
  }
}
```

[`schema_fsm.py`](src/schema_fsm.py) describes the output as a sequence of segments, each consuming one character at a time:

| Segment | Used for | Rule |
| --- | --- | --- |
| `LiteralSegment` | Keys, braces, commas, and colons | Must match fixed text exactly |
| `ChoiceSegment` | Function names, `true`/`false`, and `null` | Must remain a prefix of one of the valid options |
| `NumberSegment` | Number and integer values | Follows JSON number syntax: optional minus, no leading zeros, optional fraction and exponent (not for integers) |
| `StringSegment` | String values | Disallows raw control characters, validates escapes (`\"`, `\\`, `\uXXXX`, etc.), and ends at the closing quote |

The function name is selected first. Once complete, the state machine switches to the parameter segments for that function, in the order given by the definition file.

### Validating tokens

A token can contain several characters (for example, `",`, `"b`, or `12`) and can cross a segment boundary. To check a candidate token, the state machine simulates its characters one by one from the current state. If a segment rejects a character but is in a valid end state (such as a number that already has digits or a closed string), the machine advances to the next segment and tries that character there. A token is allowed only if all of its characters are accepted.

This also lets a number end naturally. After `5`, for example, both another digit and a token beginning with a comma may be allowed; the model chooses whether to continue the number or move on.

### Generation loop

```text
state = initial state
while output is not complete:
    if the grammar forces some text (fixed keys, rest of a name, "true"/"false"):
        append it without calling the model
    else:
        allowed = tokens accepted by the state machine
        if only one token is allowed:
            take it
        else:
            logits = model(input_ids)
            choose the allowed token with the highest logit
        append it and advance the state machine

parse the generated text, give numbers the schema's exact type, and write the result
```

The generated JSON is parsed with `json.loads` and validated with Pydantic. Values are converted to their schema type; for example, a `number` value of `2` becomes `2.0`.

### Vocabulary handling

The model's vocabulary uses a byte-level BPE alphabet. For example, `Ġ` represents a space. [`vocab.py`](src/vocab.py) uses NumPy to build that byte-to-Unicode mapping and reverses it to recover the real text of each token for the state machine. Special tokens, empty tokens, and tokens that are only a fragment of a multi-byte UTF-8 character are excluded so they cannot be generated.

## Design decisions

- **Character-level state machine:** A token-level automaton would need to be rebuilt for each vocabulary. Simulating each token's text character by character works across tokenizers and handles tokens that cross segment boundaries.
- **Model-selected function:** The function name is generated under a prefix constraint over the real function names. There is no keyword search or scoring heuristic. If only one function remains possible, the rest of its name is filled in directly.
- **Fewer model calls:** Forced text and single-option steps skip the model call. Allowed-token lists are cached per state, since states inside strings and numbers recur frequently.
- **Constrained strings:** Escape sequences are validated, preventing unterminated strings and invalid escapes.
- **Output safety:** Non-finite numbers (such as `1e999`, which Python reads as infinity) are rejected. The writer also refuses `NaN` and infinity, which are not valid JSON.
- **Robustness over completeness:** A prompt that fails is skipped with a clear warning instead of aborting the run. Setup errors stop the program with a clear message and exit code 1.
- **Pydantic models:** Data models, the state machine, segments, and the decoder use Pydantic classes. Input files are validated before a model is loaded.
- **Prompt format:** A short plain-text prompt lists each function and its parameters and description, then the request, and asks for a JSON answer. Chat templates are not used.

## Reliability and performance

### Reliability

The output is valid JSON matching the schema by construction: keys, types, and punctuation can only be produced in the allowed form; all required parameters are present; and extra keys cannot appear. This does not depend on the model. The decoder was tested with random logits (an adversarial model) many times, confirming every result parses and matches the schema.

Before accepting a call, the decoder also checks that argument values are grounded in the request: numbers must appear as numeric literals (with enough occurrences for repeated values), and strings must appear verbatim. Unquoted edge whitespace is trimmed only when the trimmed value appears in the request; explicitly quoted values preserve whitespace. For regex replacement requests, number and vowel patterns are accepted only when they match exactly the intended spans in the source string; unquoted “asterisk(s)” maps to `*`. Boolean and null values must be explicitly mentioned. Calls with ungrounded values are rejected and skipped, so incomplete prompts do not produce guessed parameters. This conservative check may also reject values that are normalized or inferred rather than copied from the request.

### Accuracy and speed

Constrained decoding guarantees format, not correctness. Choosing the right function and arguments still depends on the model. Measure performance on your own test set:

| Metric | Result |
| --- | --- |
| Prompts tested | To fill in |
| Correct function selected | To fill in (target: ≥ 90%) |
| Correct arguments | To fill in |
| Total time for all prompts | To fill in (target: < 5 min) |

The SDK reuses the model's key/value cache so each token step processes only newly appended tokens. Prompts are decoded in batches (default size 2), with padding and attention masks for different prompt lengths. Lower the batch size to 1 if GPU memory is limited. The decoder also skips model calls for forced text and single-option states, and caches allowed-token lists.

## Known limitations

- Characters that need several tokens, such as some accented or CJK characters, may not be generatable inside string values because partial-UTF-8 tokens are excluded.
- Only flat parameters of the types listed above are supported; nested objects and arrays are not supported.
- Very small models can choose the wrong function for ambiguous prompts, so prompt wording matters.

## Implementation challenges

- **Byte-level vocabulary:** Raw tokens such as `Ġhello` do not match real characters. The byte-to-Unicode mapping is reversed in `vocab.py`.
- **Tokens spanning grammar pieces:** A token such as `",` can end a string and start the next key. The state machine simulates tokens across segment boundaries when the current segment is in a valid end state.
- **Knowing when a number ends:** Unlike a string, a number has no terminator. A number is treated as finished whenever it is valid, allowing the next literal to start so the model can decide whether to continue or end it.
- **Quote placement:** An early version lost the opening quote of string values because it belonged to neither segment. Testing exposed the issue, which was fixed by making the quote part of the preceding literal.
- **Invalid JSON from huge numbers:** A value such as `1e999` becomes infinity in Python and would otherwise be written as `Infinity`. Non-finite numbers are now rejected and cannot be written.
- **Speed:** Calling the model for every token is slow. Forced text, skipped single-option steps, and cached allowed-token lists reduce model calls.

## Testing

- **State machine:** Valid outputs are accepted token by token, while invalid ones are rejected (`1.2.3`, `01`, `--5`, unterminated strings, bad escapes, and extra keys). Tests cover every supported type, functions without parameters, and function names where one is a prefix of another.
- **Adversarial decoding:** A fake model returns random logits over many seeds; every output must be parseable JSON that conforms to the schema.
- **End-to-end runs:** The full program is run on prompt files and error cases, including missing input, invalid JSON, empty or malformed definitions, unsupported parameter types, and unwritable output paths.
- **Edge cases:** Empty strings, large and negative numbers, special characters and escapes, ambiguous prompts, and functions with several parameters.
- **Static checks:** `make lint` and `make lint-strict` must pass with no errors.

## References

- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- Willard & Louf, [Efficient Guided Generation for Large Language Models](https://arxiv.org/abs/2307.09702) (2023), on constraining generation with finite state machines
- Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2), source of byte-level BPE
- [JSON specification (RFC 8259)](https://www.rfc-editor.org/rfc/rfc8259)
- [Pydantic documentation](https://docs.pydantic.dev)
- [uv documentation](https://docs.astral.sh/uv/)
- [PEP 257: Docstring conventions](https://peps.python.org/pep-0257/)
- [mypy documentation](https://mypy.readthedocs.io)
- [Flake8 documentation](https://flake8.pycqa.org)

## Use of AI

Claude (Anthropic) was used as an assistant to:

- Discuss the constrained-decoding approach and state-machine structure.
- Draft the first versions of modules in `src/schema_fsm.py` `src/vocab.py' and `pyproject.toml`, which were then reviewed and tested.
- Find and fix bugs discovered during testing, including a missing opening quote on strings and non-finite numbers.
- Draft this README.

I have read and understand all the code and can explain every part of it.
