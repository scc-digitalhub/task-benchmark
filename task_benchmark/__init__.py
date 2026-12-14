# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""task-benchmark: benchmark machine-learning models by task.

The previous ``BenchmarkManager`` is available as
``task_benchmark.legacy.BenchmarkManager`` for one release.
"""

__version__ = "0.2.0"

from task_benchmark.benchmark_manager import BenchmarkManager

__all__ = ["BenchmarkManager", "__version__"]
