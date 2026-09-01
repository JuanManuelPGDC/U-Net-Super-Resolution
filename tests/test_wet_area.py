"""Tests for wet-area computation from depth rasters."""

import numpy as np
import pytest

from floodsr.data_postprocessing import compute_wet_area


def test_compute_wet_area_counts_cells_per_range():
    # 2x2 image with cellsize 10 m -> each cell is 100 m2 = 1e-4 km2.
    img = np.array([[0.05, 0.2],
                    [0.6, 1.5]])
    areas = compute_wet_area(img, cellsize=10, limits=[0.1, 0.5, 1.0])
    # Ranges: [0.1, 0.5) -> {0.2}; [0.5, 1.0) -> {0.6}; >= 1.0 -> {1.5}.
    assert areas == pytest.approx([1e-4, 1e-4, 1e-4])


def test_compute_wet_area_dry_image_has_zero_area():
    areas = compute_wet_area(np.zeros((3, 3)), cellsize=10, limits=[0.1, 0.5, 1.0])
    assert areas == pytest.approx([0.0, 0.0, 0.0])


def test_compute_wet_area_requires_2d_input():
    with pytest.raises(ValueError):
        compute_wet_area(np.zeros((2, 2, 1)), cellsize=10)


def test_compute_wet_area_requires_positive_cellsize():
    with pytest.raises(ValueError):
        compute_wet_area(np.zeros((2, 2)), cellsize=0)
