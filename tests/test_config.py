"""Tests for configuration module."""

import pytest
import config


def test_config_paths_exist(config_obj):
    """Test that configured paths can be created."""
    assert config_obj.PDF_DIR
    assert config_obj.MATCHED_IMAGES_DIR
    assert config_obj.MODEL_CACHE_DIR


def test_config_qdrant_settings(config_obj):
    """Test Qdrant configuration."""
    assert config_obj.QDRANT_HOST
    assert config_obj.QDRANT_PORT > 0
    assert config_obj.COLLECTION_NAME
    assert config_obj.VECTOR_SIZE == 128


def test_config_batch_size(config_obj):
    """Test batch size configuration."""
    assert config_obj.BATCH_SIZE > 0
    assert config_obj.BATCH_SIZE <= 32  # Reasonable limit


def test_config_model_selection(config_obj):
    """Test model configuration."""
    assert "colpali" in config_obj.COLPALI_MODEL_NAME.lower()
    assert config_obj.NOVA_MODEL_ID
