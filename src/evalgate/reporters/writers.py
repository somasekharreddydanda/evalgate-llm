"""Output formatters: Rich terminal summary, Markdown GitHub PR report, JSON & SARIF 2.1.0."""

import json
from pathlib import Path
from rich.console import Console
from rich.table import Table
from evalgate.domain import EvalReport, RegressionComparison


def render_rich_summary(report: EvalReport, console: Console | None = None) -> None:
    c = console or Console()
    table = Table(title=f"EvalGate Quality Report ({report.total_cases} cases)")
    table.add_column("Metric", style="cyan")
    table.add_column("Mean Score", justify="right")
    for k, v in sorted(report.metric_means.items()):
        table.add_row(k, f"{v:.4f}")
    table.add_row("p95_latency_ms", f"{report.p95_latency_ms:.2f}")
    table.add_row("mean_cost_usd", f"${report.mean_cost_usd:.5f}")
    c.print(table)
    status = "[bold green]PASSED[/bold green]" if report.gates_passed else f"[bold red]FAILED: {report.gate_failures}[/bold red]"
    c.print(f"Gate Status: {status}")


def render_markdown_report(
    report: EvalReport,
    comparisons: list[RegressionComparison] | None = None,
) -> str:
    badge = "PASS" if report.gates_passed else "FAIL"
    lines = [
        f"## EvalGate Quality Gate: **{badge}**",
        "",
        f"- **Cases Evaluated:** {report.total_cases}",
        f"- **Latency (p50 / p95):** {report.p50_latency_ms} ms / {report.p95_latency_ms} ms",
        f"- **Mean Cost / Request:** ${report.mean_cost_usd:.5f}",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
    ]
    for k, v in sorted(report.metric_means.items()):
        lines.append(f"| `{k}` | `{v:.4f}` |")

    if report.gate_failures:
        lines.append("\n### Gate Failures")
        for f in report.gate_failures:
            lines.append(f"- {f}")

    if comparisons:
        lines.extend(
            [
                "",
                "### Paired Bootstrap Comparison vs. Baseline",
                "| Metric | Baseline | Candidate | Delta | 95% Bootstrap CI | Regressed? |",
                "| :--- | ---: | ---: | ---: | :---: | :---: |",
            ]
        )
        for comp in comparisons:
            lines.append(
                f"| `{comp.metric}` | {comp.baseline_mean:.4f} | {comp.candidate_mean:.4f} | "
                f"{comp.delta:+.4f} | [{comp.ci95_low:+.4f}, {comp.ci95_high:+.4f}] | "
                f"{'YES' if comp.significant_regression else 'NO'} |"
            )

    return "\n".join(lines) + "\n"


def write_sarif_report(report: EvalReport, out_path: Path) -> None:
    """Emit SARIF 2.1.0 artifact for GitHub Code Scanning / Security tab integration."""
    results = [
        {
            "ruleId": "evalgate/quality-gate",
            "level": "error",
            "message": {"text": failure},
        }
        for failure in report.gate_failures
    ]
    sarif = {
        "version": "2.1.0",
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "runs": [
            {
                "tool": {"driver": {"name": "evalgate-llm", "version": "0.1.0"}},
                "results": results,
            }
        ],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(sarif, indent=2), encoding="utf-8")
