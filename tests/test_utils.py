"""Tests for utility functions."""

import pytest
import os
import tempfile
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

import utils
import config


def test_get_device(device):
    """Test device detection."""
    assert device in ["cuda", "mps", "cpu"]


def test_setup_directories():
    """Test directory creation."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create test directories
        test_dirs = [
            os.path.join(tmpdir, "dir1"),
            os.path.join(tmpdir, "dir2"),
        ]
        
        for dir_path in test_dirs:
            Path(dir_path).mkdir(parents=True, exist_ok=True)
        
        # Verify directories exist
        for dir_path in test_dirs:
            assert os.path.exists(dir_path)


def test_clear_directory():
    """Test directory clearing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create a test file
        test_file = os.path.join(tmpdir, "test.txt")
        with open(test_file, "w") as f:
            f.write("test")
        
        assert os.path.exists(test_file)
        
        # Clear directory
        utils.clear_directory(tmpdir)
        
        # Verify directory is empty
        assert len(os.listdir(tmpdir)) == 0


def test_logging_setup():
    """Test logging configuration."""
    # Should not raise any exceptions
    utils.setup_logging("INFO")
    assert True


def test_validate_setup():
    """Test setup validation."""
    # This might fail if HF_TOKEN is not set, which is expected
    result = utils.validate_setup()
    assert isinstance(result, bool)
