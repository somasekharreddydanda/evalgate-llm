"""End-to-end CLI tests for evalgate run and compare."""

from pathlib import Path
from evalgate.cli import main


def test_cli_run_and_sarif_output(tmp_path: Path) -> None:
    examples = Path(__file__).resolve().parent.parent / "examples"
    json_out = tmp_path / "report.json"
    md_out = tmp_path / "report.md"
    sarif_out = tmp_path / "report.sarif"

    rc = main(
        [
            "run",
            "--suite",
            str(examples / "golden_suite.jsonl"),
            "--predictions",
            str(examples / "candidate_predictions.jsonl"),
            "--policy",
            str(examples / "gate_policy.yaml"),
            "--json-out",
            str(json_out),
            "--md-out",
            str(md_out),
            "--sarif-out",
            str(sarif_out),
        ]
    )
    assert rc == 0
    assert json_out.exists()
    assert md_out.exists()
    assert sarif_out.exists()
    assert "PASSED" in md_out.read_text(encoding="utf-8") or "PASS" in md_out.read_text(encoding="utf-8")
