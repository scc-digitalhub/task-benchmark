# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""Components of the previous contract, kept for one release.

The previous ``BenchmarkManager`` takes a loader yielding ``(id, data)``, an
invoker returning raw output and a per-sample evaluator. The subpackages
(``abstract``, ``data_loader``, ``deploy_manager``, ``evaluator``,
``invoker``, ``metrics_manager``) hold the implementations written for it,
with the layout they had under ``task_benchmark.impl``.

New code uses :mod:`task_benchmark.core` and :mod:`task_benchmark.impl`.
"""

from task_benchmark.legacy.benchmark_manager import BenchmarkManager

__all__ = ["BenchmarkManager"]
