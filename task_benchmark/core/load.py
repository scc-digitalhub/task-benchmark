# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""Load configuration of one benchmark (design section 5.6)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from typing import Any, Literal


@dataclass(frozen=True)
class LoadConfig:
    warmup: int = 0
    pattern: Literal["sequential", "concurrent"] = "sequential"
    concurrency: int = 1  # workers of the concurrent pattern
    min_duration_s: float | None = None  # repeat the dataset until reached
    repeats: int = 1  # rounds on one deployment
    cooldown_s: float = 0.0  # idle time between rounds
    idle_baseline_s: float = 0.0  # idle window measured before warm-up
    scoring: Literal["deferred", "inline"] = "deferred"
    request_timeout_s: float = 60.0
    max_error_rate: float = 0.5  # stop early above this
    min_requests_before_abort: int = 20  # ... once this many requests are done

    def __post_init__(self) -> None:
        if self.pattern not in ("sequential", "concurrent"):
            raise ValueError("pattern must be 'sequential' or 'concurrent'")
        if self.scoring not in ("deferred", "inline"):
            raise ValueError("scoring must be 'deferred' or 'inline'")
        for name in ("warmup", "min_requests_before_abort"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must not be negative")
        for name in ("concurrency", "repeats"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        if self.pattern == "sequential" and self.concurrency != 1:
            raise ValueError("concurrency applies to the concurrent pattern only")
        for name in ("cooldown_s", "idle_baseline_s"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must not be negative")
        if self.min_duration_s is not None and self.min_duration_s <= 0:
            raise ValueError("min_duration_s must be positive")
        if self.request_timeout_s <= 0:
            raise ValueError("request_timeout_s must be positive")
        if not 0.0 <= self.max_error_rate <= 1.0:
            raise ValueError("max_error_rate must be between 0 and 1")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> LoadConfig:
        data = dict(data or {})
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"Unknown load settings: {', '.join(unknown)}")
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
