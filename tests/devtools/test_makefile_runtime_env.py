# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-Clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Tests for the runtime-selection variables the Makefile hands its recipes.

``coreai.runtime`` checks only whether ``USE_LOCAL_COREAI`` is set, so the
Makefile must not export ``USE_LOCAL_COREAI=0``; it exports ``USE_OS_COREAI=1``
instead.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from scripts._utils import find_repo_root

REPO_ROOT = find_repo_root(Path(__file__))
MAKEFILE = REPO_ROOT / "Makefile"

pytestmark = pytest.mark.skipif(shutil.which("make") is None, reason="needs GNU make")

_PRINT_TARGET = (
    '_print_runtime_env:\n\t@echo "LOCAL=$${USE_LOCAL_COREAI-unset} OS=$${USE_OS_COREAI-unset}"\n'
)


def _recipe_env(tmp_path: Path, *make_args: str, **env: str) -> str:
    """Run a probe target with the repo Makefile and return what its recipe sees."""
    probe = tmp_path / "probe.mk"
    probe.write_text(_PRINT_TARGET)
    run_env = {
        k: v for k, v in os.environ.items() if k not in ("USE_LOCAL_COREAI", "USE_OS_COREAI")
    }
    run_env.update(env)
    result = subprocess.run(
        [
            "make",
            "--no-print-directory",
            "-f",
            str(MAKEFILE),
            "-f",
            str(probe),
            "_print_runtime_env",
            *make_args,
        ],
        cwd=REPO_ROOT,
        env=run_env,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


class TestUseLocalCoreaiOverride:
    def test_defaults_to_the_bundled_runtime(self, tmp_path: Path) -> None:
        assert _recipe_env(tmp_path) == "LOCAL=1 OS=unset"

    def test_explicit_on_keeps_the_bundled_runtime(self, tmp_path: Path) -> None:
        assert _recipe_env(tmp_path, "USE_LOCAL_COREAI=1") == "LOCAL=1 OS=unset"

    @pytest.mark.parametrize("arg", ["USE_LOCAL_COREAI=0", "USE_LOCAL_COREAI="])
    def test_off_on_the_command_line_selects_the_os_runtime(self, tmp_path: Path, arg: str) -> None:
        assert _recipe_env(tmp_path, arg) == "LOCAL=unset OS=1"

    def test_off_from_the_environment_selects_the_os_runtime(self, tmp_path: Path) -> None:
        assert _recipe_env(tmp_path, USE_LOCAL_COREAI="0") == "LOCAL=unset OS=1"
