# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""Executors of the built-in scheduler: run one case somewhere.

``inline`` runs the case in the current process. ``subprocess`` runs it in a
fresh local process, so cases share no state, and is the default of the
``local`` orchestrator. A subprocess is started as::

    python -m task_benchmark.core.executor <case.json> <result.json>
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import tempfile
import threading
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

from task_benchmark.core.provisioner import Provisioner
from task_benchmark.core.result import CaseResult, json_safe
from task_benchmark.core.runner import BenchmarkCase, RuntimeSpec, failed_result, run_case

logger = logging.getLogger(__name__)


class Executor(ABC):
    name: ClassVar[str] = "executor"

    @abstractmethod
    def run(self, case: BenchmarkCase, *, driver: Mapping[str, Any] | None = None) -> CaseResult: ...

    def close(self) -> None:
        """Release what the executor holds across cases."""


class ProvisionerCache:
    """One provisioner per serving runtime and process (design section 9)."""

    def __init__(self) -> None:
        self._provisioners: dict[str, Provisioner] = {}
        self._lock = threading.Lock()

    def get(self, runtime: RuntimeSpec) -> Provisioner:
        key = json.dumps(json_safe(runtime.to_dict()), sort_keys=True)
        with self._lock:
            if key not in self._provisioners:
                self._provisioners[key] = runtime.create_provisioner()
            return self._provisioners[key]

    def close(self) -> None:
        with self._lock:
            for provisioner in self._provisioners.values():
                try:
                    provisioner.close()
                except Exception:  # noqa: BLE001
                    logger.exception("Closing provisioner failed")
            self._provisioners.clear()


class InlineExecutor(Executor):
    """Runs each case in the current process."""

    name: ClassVar[str] = "inline"

    def __init__(self, *, provisioners: ProvisionerCache | None = None, keep_series: bool = False) -> None:
        self.provisioners = provisioners or ProvisionerCache()
        self.keep_series = keep_series

    def run(self, case: BenchmarkCase, *, driver: Mapping[str, Any] | None = None) -> CaseResult:
        try:
            provisioner = self.provisioners.get(case.runtime)
        except Exception as exc:  # noqa: BLE001 - a failed case is data
            return failed_result(case, "provisioner", f"{type(exc).__name__}: {exc}", driver=driver)
        return run_case(case, provisioner, driver=driver, keep_series=self.keep_series)

    def close(self) -> None:
        self.provisioners.close()


class SubprocessExecutor(Executor):
    """Runs each case in a fresh Python process."""

    name: ClassVar[str] = "subprocess"

    def __init__(
        self,
        *,
        python: str | None = None,
        timeout: float | None = None,
        keep_series: bool = False,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self.python = python or sys.executable
        self.timeout = timeout
        self.keep_series = keep_series
        self.env = dict(env) if env is not None else None

    def command(self, case_file: Path, result_file: Path) -> Sequence[str]:
        return [self.python, "-m", "task_benchmark.core.executor", str(case_file), str(result_file)]

    def run(self, case: BenchmarkCase, *, driver: Mapping[str, Any] | None = None) -> CaseResult:
        with tempfile.TemporaryDirectory(prefix=f"task-benchmark-{case.case_id}-") as directory:
            case_file = Path(directory) / "case.json"
            result_file = Path(directory) / "result.json"
            payload = {"case": case.to_dict(), "driver": dict(driver or {}), "keep_series": self.keep_series}
            case_file.write_text(json.dumps(json_safe(payload)), encoding="utf-8")
            try:
                completed = subprocess.run(
                    self.command(case_file, result_file),
                    capture_output=True,
                    text=True,
                    timeout=self.timeout,
                    env=self.env,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return failed_result(case, "executor", f"case exceeded {self.timeout}s", driver=driver)
            if result_file.is_file():
                try:
                    return CaseResult.from_dict(json.loads(result_file.read_text(encoding="utf-8")))
                except (ValueError, KeyError) as exc:
                    return failed_result(case, "executor", f"unreadable result: {exc}", driver=driver)
            tail = (completed.stderr or completed.stdout or "").strip().splitlines()[-20:]
            return failed_result(
                case,
                "executor",
                f"case process exited with {completed.returncode}: " + " | ".join(tail),
                driver=driver,
            )


def main(argv: Sequence[str] | None = None) -> int:
    """Run one case from a JSON file and write its result; used by ``SubprocessExecutor``."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 2:
        print("usage: python -m task_benchmark.core.executor <case.json> <result.json>", file=sys.stderr)
        return 2
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    payload = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    case = BenchmarkCase.from_dict(payload["case"])
    executor = InlineExecutor(keep_series=bool(payload.get("keep_series", False)))
    try:
        result = executor.run(case, driver=payload.get("driver"))
    finally:
        executor.close()
    Path(args[1]).write_text(result.to_json(indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
