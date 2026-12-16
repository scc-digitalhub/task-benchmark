# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""Result store, file sink and resume (design section 7.4).

::

    results/<campaign>/
        campaign.json            # spec snapshot, orchestrator handle, case index
        cases/<case-id>.json     # one CaseResult per case
        reports/                 # results.csv, model-<name>.json, comparison.md
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Iterable, Iterator, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from task_benchmark.core.result import CaseResult, json_safe


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


class ResultStore:
    """The campaign directory. Also the file sink: ``write(result)``."""

    def __init__(self, root: str | Path = "results", campaign: str | None = None, **options: Any) -> None:
        if campaign is None:
            raise ValueError("A result store needs the campaign name")
        self.root = Path(root)
        self.campaign = campaign
        self.directory = self.root / campaign
        self.cases_dir = self.directory / "cases"
        self.reports_dir = self.directory / "reports"
        self.index_file = self.directory / "campaign.json"
        self._lock = threading.Lock()

    # campaign.json -----------------------------------------------------

    def load_index(self) -> dict[str, Any]:
        if not self.index_file.is_file():
            return {"campaign": self.campaign, "cases": {}, "specs": [], "handles": []}
        return json.loads(self.index_file.read_text(encoding="utf-8"))

    def _save_index(self, index: Mapping[str, Any]) -> None:
        _write_atomic(self.index_file, json.dumps(json_safe(index), indent=2))

    def record_submission(self, spec: Mapping[str, Any], handle: Mapping[str, Any] | None, case_ids: Iterable[str]) -> None:
        """Keep the spec snapshot, the orchestrator handle and the planned cases."""
        with self._lock:
            index = self.load_index()
            index.setdefault("specs", []).append({"at": _now(), "spec": dict(spec)})
            if handle is not None:
                index.setdefault("handles", []).append({"at": _now(), **dict(handle)})
            cases = index.setdefault("cases", {})
            for case_id in case_ids:
                cases.setdefault(case_id, {"status": "planned"})
            self._save_index(index)

    def record_handle(self, handle: Mapping[str, Any]) -> None:
        """Keep the orchestrator handle, so a campaign can be collected later."""
        with self._lock:
            index = self.load_index()
            index.setdefault("handles", []).append({"at": _now(), **dict(handle)})
            self._save_index(index)

    def set_current(self, case_ids: Iterable[str]) -> None:
        """The cases the current spec generates; reports use only these."""
        with self._lock:
            index = self.load_index()
            index["current"] = sorted(set(case_ids))
            self._save_index(index)

    # results -------------------------------------------------------------

    def path_of(self, case_id: str) -> Path:
        return self.cases_dir / f"{case_id}.json"

    def write(self, result: CaseResult) -> None:
        with self._lock:
            _write_atomic(self.path_of(result.case_id), result.to_json(indent=2))
            index = self.load_index()
            index.setdefault("cases", {})[result.case_id] = {
                "status": result.status,
                "model": result.case.get("model", {}).get("name"),
                "profile": result.case.get("target", {}).get("profile"),
                "reason": result.reason,
                "written_at": _now(),
            }
            self._save_index(index)

    def read(self, case_id: str) -> CaseResult | None:
        path = self.path_of(case_id)
        if not path.is_file():
            return None
        return CaseResult.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def results(self, case_ids: Iterable[str] | None = None) -> Iterator[CaseResult]:
        if case_ids is not None:
            for case_id in case_ids:
                result = self.read(case_id)
                if result is not None:
                    yield result
            return
        if not self.cases_dir.is_dir():
            return
        for path in sorted(self.cases_dir.glob("*.json")):
            yield CaseResult.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def current_results(self) -> list[CaseResult]:
        """Results of the cases the current spec generates."""
        current = self.load_index().get("current")
        return list(self.results(current if current is not None else None))

    def completed(self, statuses: Iterable[str] = ("ok",)) -> set[str]:
        """Identifiers of the cases with one of ``statuses``; resume leaves them out."""
        wanted = set(statuses)
        return {r.case_id for r in self.results() if r.status in wanted}


# ----------------------------------------------------------------------
# Extra sinks (output.sinks in the spec)
# ----------------------------------------------------------------------


class Sinks:
    """The extra destinations of ``output.sinks``; the file store is always written apart.

    Each sink is created by name with its options and gets every result with
    ``write(result)``. A failing sink is logged and never stops a campaign.
    """

    def __init__(self, refs: Iterable[Any] = ()) -> None:
        from task_benchmark.core import registry

        self.sinks: list[Any] = []
        for ref in refs:
            name = ref if isinstance(ref, str) else ref.name
            options = {} if isinstance(ref, str) else dict(ref.options)
            if name == "file":  # the campaign store, written anyway
                continue
            self.sinks.append(registry.create("sink", name, **options))

    def __bool__(self) -> bool:
        return bool(self.sinks)

    def write(self, result: CaseResult) -> None:
        import logging

        for sink in self.sinks:
            try:
                sink.write(result)
            except Exception:  # noqa: BLE001 - a sink must not stop the campaign
                logging.getLogger(__name__).exception(
                    "Sink %s failed for case %s", getattr(sink, "name", type(sink).__name__), result.case_id
                )
