# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""Command line: ``task-benchmark run | cases | report | cleanup <spec>``."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from task_benchmark.core import registry
from task_benchmark.core.cluster import ClusterMap
from task_benchmark.core.matrix import expand
from task_benchmark.core.plan import build_plan
from task_benchmark.core.report import write_reports
from task_benchmark.core.runner import BenchmarkCase
from task_benchmark.core.spec import BenchmarkSpec, SpecError
from task_benchmark.core.store import ResultStore, Sinks

logger = logging.getLogger("task_benchmark.cli")


def _store(spec: BenchmarkSpec, output: str | None) -> ResultStore:
    return ResultStore(output or spec.output.dir, spec.name)


def _cluster(spec: BenchmarkSpec) -> ClusterMap | None:
    return ClusterMap.from_spec_section(spec.cluster) if spec.cluster else None


def _sweep(spec: BenchmarkSpec) -> int:
    """Stop services left by interrupted cases of the campaign, on every runtime."""
    stopped = 0
    for runtime in spec.runtimes.values():
        try:
            provisioner = runtime.create_provisioner()
            try:
                stopped += len(provisioner.sweep(spec.name))
            finally:
                provisioner.close()
        except Exception as exc:  # noqa: BLE001 - a sweep must not stop the campaign
            logger.warning("Sweep of runtime '%s' failed: %s", runtime.name, exc)
    return stopped


def _select(cases: list[BenchmarkCase], wanted: Sequence[str] | None) -> list[BenchmarkCase]:
    if not wanted:
        return cases
    selected = [c for c in cases if any(c.case_id.startswith(w) for w in wanted)]
    if not selected:
        raise SystemExit(f"No case matches {', '.join(wanted)}")
    return selected


def command_run(args: argparse.Namespace) -> int:
    spec = BenchmarkSpec.load_file(args.spec)
    cases = expand(spec)
    store = _store(spec, args.output)
    store.set_current(c.case_id for c in cases)
    selected = _select(cases, args.case)

    if not args.resume:
        done: set[str] = set()
    elif args.retry_failed:
        done = store.completed(("ok",))
    else:
        done = store.completed(("ok", "failed", "skipped"))
    plan = build_plan(
        spec.name,
        selected,
        done=done,
        max_parallel=spec.orchestrator.max_parallel,
        driver_profile=spec.orchestrator.driver_profile,
    )
    print(f"Campaign '{spec.name}': {len(cases)} cases, {len(plan.cases)} to run, {len(plan.skipped)} already done")
    if not plan.cases:
        write_reports(store.current_results(), store.reports_dir, _cluster(spec))
        return 0

    options = dict(spec.orchestrator.options)
    if args.executor:
        options["executor"] = args.executor
    orchestrator = registry.create(
        "orchestrator", spec.orchestrator.kind, store=store, keep_series=spec.output.keep_series, **options
    )
    problems = orchestrator.check(plan)
    if problems:
        for problem in problems:
            print(f"error: {problem}", file=sys.stderr)
        return 2

    swept = _sweep(spec)
    if swept:
        print(f"Stopped {swept} services left by earlier runs")
    store.record_submission(spec.raw, None, [c.case_id for c in plan.cases])

    sinks = Sinks(spec.output.sinks)

    def report_case(result: object) -> None:
        print(f"  {result.case_id} {result.status}" + (f": {result.reason}" if result.reason else ""))  # type: ignore[attr-defined]
        sinks.write(result)  # type: ignore[arg-type]

    if hasattr(orchestrator, "on_result"):
        orchestrator.on_result = report_case
    try:
        handle = orchestrator.submit(plan)
        store.record_handle(handle.to_dict())
        status = orchestrator.wait(handle)
    finally:
        _sweep(spec)
    reports = write_reports(store.current_results(), store.reports_dir, _cluster(spec))
    print(f"Finished: {status.ok} ok, {status.failed} failed, {status.skipped} skipped")
    print(f"Results in {store.directory}; reports: {', '.join(p.name for p in reports)}")
    return 0 if status.failed == 0 else 1


def command_cases(args: argparse.Namespace) -> int:
    spec = BenchmarkSpec.load_file(args.spec)
    store = _store(spec, args.output)
    for case in expand(spec):
        result = store.read(case.case_id)
        status = result.status if result else "-"
        target = case.target.profile + (f"/{case.target.arch}" if case.target.arch else "")
        print(f"{case.case_id}  {status:8} {case.model.name:24} {case.runtime.name:12} {target:24} {case.load.pattern}")
    return 0


def command_report(args: argparse.Namespace) -> int:
    spec = BenchmarkSpec.load_file(args.spec)
    store = _store(spec, args.output)
    store.set_current(c.case_id for c in expand(spec))
    reports = write_reports(store.current_results(), store.reports_dir, _cluster(spec))
    print("\n".join(str(p) for p in reports))
    return 0


def command_cleanup(args: argparse.Namespace) -> int:
    spec = BenchmarkSpec.load_file(args.spec)
    print(f"Stopped {_sweep(spec)} services of campaign '{spec.name}'")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="task-benchmark", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true", help="log progress")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="run the cases of a spec")
    run.add_argument("spec", type=Path)
    run.add_argument("--no-resume", dest="resume", action="store_false", help="run every case again")
    run.add_argument("--retry-failed", action="store_true", help="run failed and skipped cases again")
    run.add_argument("--case", action="append", help="run only cases whose identifier starts with this")
    run.add_argument("--executor", choices=("subprocess", "inline"), help="override the local executor")
    run.add_argument("--output", help="result directory; default from the spec")
    run.set_defaults(handler=command_run)

    for name, handler, text in (
        ("cases", command_cases, "list the cases of a spec and their status"),
        ("report", command_report, "write the reports of a campaign"),
        ("cleanup", command_cleanup, "stop services left by interrupted cases"),
    ):
        sub = commands.add_parser(name, help=text)
        sub.add_argument("spec", type=Path)
        sub.add_argument("--output", help="result directory; default from the spec")
        sub.set_defaults(handler=handler)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        return args.handler(args)
    except SpecError as exc:
        print(f"Invalid spec: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
