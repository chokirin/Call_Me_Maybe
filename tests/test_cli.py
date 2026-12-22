from pathlib import Path

import pytest

from src.__main__ import parse_args, run


def test_default_output_is_peer_review_output_path() -> None:
    args = parse_args([])

    assert args.output == "data/output/function_calling_results.json"


@pytest.mark.parametrize("input_kind", ["malformed", "missing"])
@pytest.mark.parametrize("preexisting_output", [False, True])
def test_input_errors_do_not_create_or_modify_output(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    input_kind: str,
    preexisting_output: bool,
) -> None:
    functions_path = tmp_path / "functions.json"
    functions_path.write_text('[{"name": "f", "parameters": {}}]')
    input_path = tmp_path / "input.json"
    if input_kind == "malformed":
        input_path.write_text("{")

    output_path = tmp_path / "output.json"
    previous_contents = '[{"previous": "result"}]'
    if preexisting_output:
        output_path.write_text(previous_contents)

    args = parse_args(
        [
            "--functions_definition", str(functions_path),
            "--input", str(input_path),
            "--output", str(output_path),
        ]
    )

    assert run(args) == 1
    assert output_path.exists() is preexisting_output
    if preexisting_output:
        assert output_path.read_text() == previous_contents
    message = (
        "Output not written; any existing file was left unchanged: "
        f"{output_path}"
    )
    assert message in capsys.readouterr().err
