import os
import sys

import pytest

from config.config import parse_args

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(REPO_ROOT, 'config')


@pytest.mark.parametrize(
    'config_name, expected_segment_len',
    [
        ('fol_ego_train.yaml', 16),
        ('fol_ego_test.yaml', 16),
        ('ego_pred_config.yaml', 32),
        ('test_A3D.yaml', 16),
        ('test_taiwan_sa.yaml', 16),
    ],
)
def test_parse_args_loads_yaml_config(monkeypatch, config_name, expected_segment_len):
    config_path = os.path.join(CONFIG_DIR, config_name)
    monkeypatch.setattr(sys, 'argv', ['prog', '--load_config', config_path])

    args = parse_args()

    assert args.segment_len == expected_segment_len


def test_parse_args_handles_empty_yaml_config(monkeypatch, tmp_path):
    empty_config = tmp_path / 'empty.yaml'
    empty_config.write_text('', encoding='utf-8')
    monkeypatch.setattr(sys, 'argv', ['prog', '--load_config', str(empty_config)])

    args = parse_args()

    assert args.config_file is None


def test_parse_args_without_config_file(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['prog'])

    args = parse_args()

    assert args.config_file is None
