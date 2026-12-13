"""Command-line interface for EvalGate (`evalgate run`, `evalgate compare`)."""

import argparse
import asyncio
import json
from pathlib import Path
import sys
import yaml
from evalgate.domain import EvalCase, GatePolicy, SystemOutput
from evalgate.reporters.writers import render_markdown_report, render_rich_summary, write_sarif_report
from evalgate.runner.engine import EvaluationEngine


def _load_cases(path: Path) -> list[EvalCase]:
    return [EvalCase.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_outputs(path: Path) -> dict[str, SystemOutput]:
    outs = [SystemOutput.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {o.case_id: o for o in outs}


def _load_policy(path: Path | None) -> GatePolicy:
    if path is None or not path.exists():
        return GatePolicy()
    return GatePolicy.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")) or {})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evalgate", description="CI/CD Quality Gate CLI for RAG & Agents")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run", help="Evaluate predictions against a golden suite and gate policy")
    run_p.add_argument("--suite", type=Path, required=True)
    run_p.add_argument("--predictions", type=Path, required=True)
    run_p.add_argument("--policy", type=Path, default=None)
    run_p.add_argument("--json-out", type=Path, default=None)
    run_p.add_argument("--md-out", type=Path, default=None)
    run_p.add_argument("--sarif-out", type=Path, default=None)

    cmp_p = sub.add_parser("compare", help="Compare candidate vs. baseline runs with paired bootstrap CIs")
    cmp_p.add_argument("--suite", type=Path, required=True)
    cmp_p.add_argument("--baseline", type=Path, required=True)
    cmp_p.add_argument("--candidate", type=Path, required=True)
    cmp_p.add_argument("--policy", type=Path, default=None)
    cmp_p.add_argument("--md-out", type=Path, default=None)

    args = parser.parse_args(argv)
    engine = EvaluationEngine()
    cases = _load_cases(args.suite)
    policy = _load_policy(args.policy)

    if args.cmd == "run":
        outputs = _load_outputs(args.predictions)
        report = asyncio.run(engine.evaluate_outputs(cases, outputs, policy))
        render_rich_summary(report)
        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        if args.md_out:
            args.md_out.parent.mkdir(parents=True, exist_ok=True)
            args.md_out.write_text(render_markdown_report(report), encoding="utf-8")
        if args.sarif_out:
            write_sarif_report(report, args.sarif_out)
        return 0 if report.gates_passed else 1

    if args.cmd == "compare":
        base_out = _load_outputs(args.baseline)
        cand_out = _load_outputs(args.candidate)
        base_rep = asyncio.run(engine.evaluate_outputs(cases, base_out, policy))
        cand_rep = asyncio.run(engine.evaluate_outputs(cases, cand_out, policy))
        comps = engine.compare_reports(base_rep, cand_rep, max_allowed_drop=policy.max_allowed_regression_drop)
        md = render_markdown_report(cand_rep, comparisons=comps)
        if args.md_out:
            args.md_out.parent.mkdir(parents=True, exist_ok=True)
            args.md_out.write_text(md, encoding="utf-8")
        print(md)
        regressed = any(c.significant_regression for c in comps)
        return 0 if (cand_rep.gates_passed and not regressed) else 2

    return 0


if __name__ == "__main__":
    sys.exit(main())
