# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""Provisioners: prepare, deploy and tear down models (design section 6.2).

Teardown has two lines of defence. ``deploy`` is a context manager, so the
service stops on normal exit, on an exception and on interruption. Every
service is also started with labels, so ``sweep`` can find and stop what a
killed process left behind.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from typing import Any, ClassVar

from task_benchmark.core.deployment import Deployment, ModelRef, PreparedModel, Target
from task_benchmark.core.metrics_manager import MetricsManager

TOOL_NAME = "task-benchmark"
LABEL_TOOL = "task-benchmark/tool"
LABEL_CAMPAIGN = "task-benchmark/campaign"
LABEL_CASE = "task-benchmark/case"


def deployment_labels(campaign: str, case_id: str) -> dict[str, str]:
    """Labels every service is started with, so a sweep can find it."""
    return {LABEL_TOOL: TOOL_NAME, LABEL_CAMPAIGN: campaign, LABEL_CASE: case_id}


class Provisioner(ABC):
    """Prepares models, deploys them on targets and tears them down."""

    name: ClassVar[str] = "provisioner"

    def __init__(self, **options: Any) -> None:
        self.options = dict(options)

    def prepare(self, model: ModelRef, target: Target) -> PreparedModel:
        """Build and compile for the target, or find what already exists.

        Idempotent by lookup: a second call finds the output of the first.
        The default needs no preparation.
        """
        return PreparedModel(model=model, target=target, reference=model.source, reused=True)

    @abstractmethod
    def deploy(
        self, prepared: PreparedModel, target: Target, *, labels: Mapping[str, str]
    ) -> AbstractContextManager[Deployment]:
        """Start the service, wait until it is ready, yield it, stop it on exit."""

    def metrics_manager(self, deployment: Deployment) -> MetricsManager | None:
        """The default runtime-metrics source, connected to this deployment."""
        return None

    def sweep(self, campaign: str) -> Sequence[Mapping[str, str]]:
        """Stop services left by interrupted cases of the campaign.

        Returns the labels of the services that were stopped. A provisioner
        whose services cannot outlive the process has nothing to sweep.
        """
        return []

    def close(self) -> None:
        """Release clients held across cases."""
