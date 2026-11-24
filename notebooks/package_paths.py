"""Shared paths and persistent handoffs for the figure notebooks.

Locations come from, in order of precedence: real ``BASALT_*`` environment
variables, then the ``[paths]`` table of ``basalt.config.toml`` next to this file.
Copy ``basalt.config.template.toml`` to ``basalt.config.toml`` and fill it in; the
filled file is git-ignored and may hold site-specific paths.
"""
from __future__ import annotations

import json
import os
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIG_FILE = ROOT / "basalt.config.toml"
CONFIG_TEMPLATE = ROOT / "basalt.config.template.toml"
CONFIG_KEYS = (
    "data_base", "output_root", "pretest_processed_zip", "pretest_processed_dir",
    "pretest_existing_run", "cohort_existing_run", "cohort_run",
)


def load_config() -> dict[str, str]:
    """Export ``[paths]`` entries of basalt.config.toml as BASALT_* variables.

    Variables already set in the environment win. Returns the entries applied.
    """
    if not CONFIG_FILE.is_file():
        return {}
    with CONFIG_FILE.open("rb") as handle:
        table = tomllib.load(handle).get("paths", {})
    unknown = sorted(set(table) - set(CONFIG_KEYS))
    if unknown:
        raise ValueError(f"Unknown keys in {CONFIG_FILE}: {unknown}. Allowed: {list(CONFIG_KEYS)}")
    applied = {}
    for key, value in table.items():
        name = f"BASALT_{key.upper()}"
        if str(value).strip() and name not in os.environ:
            os.environ[name] = os.path.expanduser(str(value).strip())
            applied[name] = os.environ[name]
    return applied


load_config()
OUTPUTS = Path(os.environ.get("BASALT_OUTPUT_ROOT") or ROOT / "outputs")


def data_base() -> Path:
    value = os.environ.get("BASALT_DATA_BASE")
    if not value:
        raise RuntimeError(
            "No data location is configured. Copy basalt.config.template.toml to "
            f"basalt.config.toml in {ROOT} and set data_base, or set BASALT_DATA_BASE.")
    return Path(value)


def pretest_processed_dir() -> Path:
    override = os.environ.get("BASALT_PRETEST_PROCESSED_DIR")
    return Path(override) if override else data_base() / "BagIt/CT/pre-test/processed/data"


def pretest_zip() -> Path:
    override = os.environ.get("BASALT_PRETEST_PROCESSED_ZIP")
    return Path(override) if override else data_base() / "BagIt/CT/pre-test/processed.zip"


def write_handoff(name: str, run: Path) -> Path:
    folder = OUTPUTS / name
    folder.mkdir(parents=True, exist_ok=True)
    pointer = folder / "latest.json"
    pointer.write_text(json.dumps({"run_dir": str(Path(run).resolve())}, indent=2), encoding="utf-8")
    return pointer


def read_handoff(name: str, required: str) -> Path:
    pointer = OUTPUTS / name / "latest.json"
    if not pointer.is_file():
        raise FileNotFoundError(f"Run the upstream {name} notebook first: {pointer}")
    run = Path(json.loads(pointer.read_text(encoding="utf-8"))["run_dir"])
    if not (run / required).is_file():
        raise FileNotFoundError(f"Incomplete upstream output: {run / required}")
    return run


def pretest_processed_file(filename: str) -> Path:
    """Resolve one reconstructed pre-test HDF5, extracting from its ZIP if needed."""
    import shutil
    from zipfile import ZipFile

    if Path(filename).name != filename or not filename.endswith(".hdf5"):
        raise ValueError("Expected a pre-test HDF5 basename")
    source_dir = pretest_processed_dir()
    direct = source_dir / filename
    if direct.is_file():
        return direct
    target = OUTPUTS / "inputs/pretest_processed" / filename
    if target.is_file():
        return target
    archive = pretest_zip()
    if not archive.is_file():
        raise FileNotFoundError(f"Missing {direct} and {archive}")
    with ZipFile(archive) as zipped:
        members = [name for name in zipped.namelist() if Path(name).name == filename]
        if len(members) != 1:
            raise FileNotFoundError(f"Expected one {filename} in {archive}; found {len(members)}")
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".partial")
        try:
            with zipped.open(members[0]) as inp, temporary.open("wb") as out:
                shutil.copyfileobj(inp, out, 8 * 1024 * 1024)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
    return target
