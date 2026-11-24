"""Tests for the workflow modules merged in from the unified manuscript notebooks."""
import io
import json

import h5py
import numpy as np
import pytest
import SimpleITK as sitk

from basalt_processing.porosity import disc_mask, threshold_counts
from basalt_processing.registration import (
    IncompleteCompositeTransformError,
    read_transform_h5,
    write_transform_h5,
)
from basalt_processing.workflow_common import Tee, save_json


def test_disc_mask_counts_boundary_pixels_only_when_inclusive():
    strict = disc_mask((7, 7), (3, 3), 3, inclusive=False)
    inclusive = disc_mask((7, 7), (3, 3), 3, inclusive=True)

    assert strict.sum() == 25
    assert inclusive.sum() == 29


def test_threshold_counts_counts_values_below_the_threshold_inside_the_disc():
    block = np.stack([np.full((7, 7), 20000), np.full((7, 7), 21000)]).astype(np.uint16)
    disc = disc_mask((7, 7), (3, 3), 3, inclusive=False)

    assert threshold_counts(block, disc, 21000) == (25, 50)


def test_threshold_counts_rejects_a_mismatched_grid():
    block = np.zeros((2, 6, 7), dtype=np.uint16)
    disc = disc_mask((7, 7), (3, 3), 3)

    with pytest.raises(ValueError):
        threshold_counts(block, disc, 21000)


def test_save_json_writes_atomically_and_rejects_nan(tmp_path):
    target = tmp_path / "value.json"
    save_json(target, {"x": 1.5})

    assert json.loads(target.read_text(encoding="utf-8")) == {"x": 1.5}
    assert not list(tmp_path.glob("*.partial"))

    with pytest.raises(ValueError):
        save_json(tmp_path / "bad.json", {"x": float("nan")})
    assert not list(tmp_path.glob("*.partial"))


def test_tee_writes_to_every_stream():
    first, second = io.StringIO(), io.StringIO()

    Tee(first, second).write("hello")

    assert first.getvalue() == "hello"
    assert second.getvalue() == "hello"


def test_read_transform_h5_refuses_an_incomplete_composite(tmp_path):
    with h5py.File(tmp_path / "t.h5", "w") as handle:
        group = handle.create_group("transform")
        group.attrs["type"] = "CompositeTransform"
        group.attrs["dimension"] = 3
        group.attrs["parameters"] = [0.0] * 6

        with pytest.raises(IncompleteCompositeTransformError):
            read_transform_h5(handle, "transform")


def test_nested_composite_transform_round_trips(tmp_path):
    euler = sitk.Euler3DTransform()
    euler.SetParameters((0.1, 0.0, 0.0, 1.0, 2.0, 3.0))
    affine = sitk.AffineTransform(3)
    composite = sitk.CompositeTransform(3)
    composite.AddTransform(euler)
    composite.AddTransform(affine)

    with h5py.File(tmp_path / "t.h5", "w") as handle:
        write_transform_h5(handle, "transform", composite)
        restored = sitk.CompositeTransform(read_transform_h5(handle, "transform"))

    assert restored.GetNumberOfTransforms() == 2
    for index in range(2):
        np.testing.assert_allclose(
            restored.GetNthTransform(index).GetParameters(),
            composite.GetNthTransform(index).GetParameters(),
        )
