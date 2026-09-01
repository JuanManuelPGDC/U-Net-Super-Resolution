"""Tests for patch stitching and ASCII grid export."""

import pytest
import torch

from floodsr.data_postprocessing import save_tensor_as_ascii_grids, stitch_tensor


def test_stitch_tensor_arranges_patches_in_a_grid():
    # 2 samples x 4 patches (2x2 grid) of 1x1 patches with unique values.
    patches = torch.arange(8, dtype=torch.float32).reshape(8, 1, 1, 1)
    stitched = stitch_tensor(patches, n_samples=2, n_subs=4, n_cols=2)
    assert stitched.shape == (2, 2, 2, 1)
    assert torch.equal(stitched[0, :, :, 0], torch.tensor([[0., 1.], [2., 3.]]))
    assert torch.equal(stitched[1, :, :, 0], torch.tensor([[4., 5.], [6., 7.]]))


def test_stitch_tensor_requires_n_cols():
    with pytest.raises(ValueError):
        stitch_tensor(torch.zeros(4, 1, 1, 1), n_samples=1, n_subs=4, n_cols=None)


def test_save_tensor_as_ascii_grids_writes_header_and_nodata(tmp_path):
    data = torch.tensor([[[[1.0], [2.0]], [[3.0], [float('nan')]]]])  # (1, 2, 2, 1)
    save_tensor_as_ascii_grids(data, xllcorner=10, yllcorner=20, cell_size=30,
                               filename=str(tmp_path / 'grid'), file_extension='txt')
    lines = (tmp_path / 'grid_0.txt').read_text().strip().split('\n')
    assert lines[0].split() == ['ncols', '2']
    assert lines[1].split() == ['nrows', '2']
    assert lines[2].split() == ['xllcorner', '10']
    assert lines[3].split() == ['yllcorner', '20']
    assert lines[4].split() == ['cellsize', '30']
    assert lines[5].split() == ['NODATA_value', '-9999']
    assert lines[6].split() == ['1.0', '2.0']
    assert lines[7].split() == ['3.0', '-9999']  # NaN cells are written as NODATA
