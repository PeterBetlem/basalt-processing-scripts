"""Guards for the package metadata: console scripts and notebook dependencies."""
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def _pyproject() -> dict:
    return tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))


SCRIPTS = _pyproject()["project"]["scripts"]


@pytest.mark.parametrize("name", sorted(SCRIPTS))
def test_console_script_answers_help(name):
    module, function = SCRIPTS[name].split(":")
    code = (
        "import sys; "
        f"sys.argv = [{name!r}, '--help']; "
        f"from {module} import {function}; "
        f"sys.exit({function}())"
    )

    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )

    assert result.returncode == 0, result.stderr


def test_pyproject_declares_the_notebook_dependencies():
    dependencies = _pyproject()["project"]["dependencies"]
    names = {re.split(r"[<>=!~\[ ;]", entry, maxsplit=1)[0].lower() for entry in dependencies}

    assert {"algotom", "ipython", "jupyterlab", "pyvista"} <= names
