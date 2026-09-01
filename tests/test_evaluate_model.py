"""Tests for models.evaluate_model return values on tiny CPU data."""

import torch

from floodsr import models


class _ZeroModel(torch.nn.Module):
    """Returns zero depth maps of the fine-grid size."""

    def forward(self, coarse, topo):
        return torch.zeros(coarse.shape[0], 4, 4, 1)


def _tiny_inputs(n):
    torch.manual_seed(0)
    X = (torch.rand(n, 2, 2, 1), torch.rand(n, 4, 4, 1))
    y = torch.rand(n, 4, 4, 1)
    z = torch.rand(n, 4, 4, 1)
    return X, y, z


def test_evaluate_model_returns_three_metric_tuples_and_batch_count():
    criterion = models.MAEMSELoss(omega_mse=0.0)
    X, y, z = _tiny_inputs(20)
    model_m, subgrid_m, bicubic_m, n_batches = models.evaluate_model(
        _ZeroModel(), criterion, X, y, z, device='cpu',
        grouping_parameter_for_subgrid_rows=2, grouping_parameter_for_subgrid_cols=2)
    assert len(model_m) == 12  # model tuple includes the leading loss sum
    assert len(subgrid_m) == 11
    assert len(bicubic_m) == 11
    assert n_batches == 3  # ceil(20 / EVALUATION_BATCH_SIZE)


def test_evaluate_model_counts_batches_per_dataset_size():
    criterion = models.MAEMSELoss(omega_mse=0.0)
    for n, expected in [(8, 1), (9, 2), (17, 3)]:
        X, y, z = _tiny_inputs(n)
        *_, n_batches = models.evaluate_model(
            _ZeroModel(), criterion, X, y, z, device='cpu',
            grouping_parameter_for_subgrid_rows=2, grouping_parameter_for_subgrid_cols=2)
        assert n_batches == expected


def test_evaluate_model_metrics_are_finite_and_non_negative():
    criterion = models.MAEMSELoss(omega_mse=0.0)
    X, y, z = _tiny_inputs(8)
    model_m, subgrid_m, bicubic_m, _ = models.evaluate_model(
        _ZeroModel(), criterion, X, y, z, device='cpu',
        grouping_parameter_for_subgrid_rows=2, grouping_parameter_for_subgrid_cols=2)
    for value in model_m + subgrid_m + bicubic_m:
        assert value >= 0.0
        assert torch.isfinite(torch.tensor(value))
