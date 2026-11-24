from pathlib import Path

from basalt_processing.paths import ensure_parent


def test_ensure_parent_creates_output_parent(tmp_path):
    out = ensure_parent(tmp_path / "nested" / "file.csv")
    assert out == tmp_path / "nested" / "file.csv"
    assert Path(out).parent.exists()
