"""Test configuration and fixtures."""

import pytest
import os
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import config
from utils import get_device


@pytest.fixture
def device():
    """Get device for testing."""
    return get_device()


@pytest.fixture
def config_obj():
    """Get configuration object."""
    return config


@pytest.fixture(scope="session")
def test_pdf_dir(tmp_path_factory):
    """Create a temporary directory for test PDFs."""
    return tmp_path_factory.mktemp("test_pdfs")
