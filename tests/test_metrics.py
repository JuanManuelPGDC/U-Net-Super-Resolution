"""Tests for metric reduction and the results table printer."""

import pytest

from floodsr.data_postprocessing import print_metrics_table, reduce_metrics

# Tuple layouts returned by models.evaluate_model.
MODEL_TUPLE = (2.0, 8.0, 4.0, 10.0, 2.0, 1.0, 5.0, 0.3, 3.0, 6.0, 2.0, 2.0)
SIMPLE_TUPLE = MODEL_TUPLE[1:]


def test_reduce_metrics_model_with_loss():
    m = reduce_metrics(MODEL_TUPLE, n_batches=2, has_loss=True)
    assert m['loss'] == pytest.approx(1.0)
    assert m['mse'] == pytest.approx(8.0 / 10)
    assert m['mae'] == pytest.approx(4.0 / 10)
    assert m['masked_mse'] == pytest.approx(2.0 / 5)
    assert m['masked_mae'] == pytest.approx(1.0 / 5)
    assert m['vol_err'] == pytest.approx((0.3 / 3) * 100)
    assert m['far'] == pytest.approx(2 / 8 * 100)  # FP / (TP + FP)
    assert m['hit'] == pytest.approx(6 / 8 * 100)  # TP / (TP + FN)
    assert m['csi'] == pytest.approx(6 / 10 * 100)  # TP / (TP + FP + FN)


def test_reduce_metrics_without_loss():
    m = reduce_metrics(SIMPLE_TUPLE, has_loss=False)
    assert m['loss'] is None
    assert m['mse'] == pytest.approx(8.0 / 10)
    assert m['csi'] == pytest.approx(6 / 10 * 100)


def test_reduce_metrics_zero_denominators_are_safe():
    zero = tuple([0.0] * 11)
    m = reduce_metrics(zero, has_loss=False)
    assert m['mse'] == 0.0
    assert m['masked_mse'] == 0.0
    assert m['vol_err'] == 0.0
    assert m['far'] == 0.0
    assert m['hit'] == 0.0
    assert m['csi'] == 0.0


def test_reduce_metrics_batch_count_is_floored_at_one():
    m = reduce_metrics((0.9,) + SIMPLE_TUPLE, n_batches=0, has_loss=True)
    assert m['loss'] == pytest.approx(0.9)


def test_print_metrics_table_output(capsys):
    model_m = reduce_metrics(MODEL_TUPLE, n_batches=2, has_loss=True)
    subgrid_m = reduce_metrics(SIMPLE_TUPLE, has_loss=False)
    bicubic_m = reduce_metrics(SIMPLE_TUPLE, has_loss=False)
    print_metrics_table('Demo Results', model_m, subgrid_m, bicubic_m, 0.01)
    out = capsys.readouterr().out
    assert 'Demo Results' in out
    assert 'Metrics for threshold 0.01 (HIT, FAR and CSI pooled over all pixels and samples):' in out
    assert 'Loss (Model Only)' in out
    assert '|     N/A' in out  # loss column is only defined for the model
    for metric in ('MSE', 'MAE', 'Masked MSE', 'Masked MAE', 'Volume Rel Err (%)', 'HIT (%)', 'FAR (%)', 'CSI (%)'):
        assert metric in out
    assert out.startswith('\n==')
    assert out.rstrip().endswith('==')
