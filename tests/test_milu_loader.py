"""Unit tests for MILU and MILU-1.5 dataset loading dispatch."""

from unittest.mock import patch

from marathi_llm.eval.milu import load_milu_dataset


def test_load_milu_v1_uses_config_name():
    with patch("marathi_llm.eval.milu.load_dataset") as mock_load:
        load_milu_dataset("ai4bharat/MILU", split="validation")
        mock_load.assert_called_once_with("ai4bharat/MILU", "Marathi", split="validation")


def test_load_milu_v1_5_uses_data_dir():
    with patch("marathi_llm.eval.milu.load_dataset") as mock_load:
        load_milu_dataset("ai4bharat/MILU-1.5", split="test")
        mock_load.assert_called_once_with("ai4bharat/MILU-1.5", data_dir="Marathi", split="test")
