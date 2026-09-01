"""Tests for the KEY=VALUE configuration parser."""

from floodsr.data_preparation import load_info_model


def test_load_info_model_parses_python_literals(tmp_path):
    cfg_file = tmp_path / 'config.txt'
    cfg_file.write_text(
        "A=1\n"
        "B='text'\n"
        "C=[1.0, 2.0]\n"
        "D=True\n"
        "E=2.5e-3\n"
        "# comment line\n"
        "\n"
    )
    cfg = load_info_model(str(cfg_file))
    assert cfg['A'] == 1
    assert cfg['B'] == 'text'
    assert cfg['C'] == [1.0, 2.0]
    assert cfg['D'] is True
    assert cfg['E'] == 2.5e-3


def test_load_info_model_warns_on_unparseable_value(tmp_path, capsys):
    cfg_file = tmp_path / 'config.txt'
    cfg_file.write_text("GOOD=1\nBAD='unclosed\n")
    cfg = load_info_model(str(cfg_file))
    assert cfg['BAD'] == "'unclosed"  # raw string fallback keeps the run alive
    assert 'Warning' in capsys.readouterr().out


def test_load_info_model_warns_on_line_without_equals(tmp_path, capsys):
    cfg_file = tmp_path / 'config.txt'
    cfg_file.write_text("GOOD=1\nGARBAGE\n")
    cfg = load_info_model(str(cfg_file))
    assert cfg == {'GOOD': 1}
    assert 'malformed' in capsys.readouterr().out
