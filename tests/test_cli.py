from src.__main__ import parse_args


def test_default_output_is_peer_review_output_path() -> None:
    args = parse_args([])

    assert args.output == "data/output/function_calling_results.json"
