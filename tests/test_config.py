"""
Unit tests for config.py
"""
import os
import sys

# Ensure parent directory is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import config


def test_default_config_values():
    assert config.GPU_LAYERS == 0
    assert config.CPU_THREADS >= 1
    assert config.CONTEXT_SIZE >= 512
    assert config.BATCH_SIZE >= 16
    assert config.DEFAULT_MAX_TOKENS >= 64
    assert config.MAX_INPUT_CHARS > 500


def test_huggingface_repo_config():
    assert isinstance(config.HF_REPO_ID, str)
    assert len(config.HF_REPO_ID) > 0
    assert config.HF_FILENAME.endswith(".gguf")
    assert len(config.EXPECTED_SHA256) == 64


def test_secret_retrieval_fallback():
    # Test fallback to environment variable
    os.environ["TEST_SECRET_KEY"] = "test_val_123"
    val = config.get_secret("TEST_SECRET_KEY", "default")
    assert val == "test_val_123"
    
    # Test fallback to default when missing
    val_missing = config.get_secret("NON_EXISTENT_KEY_XYZ", "fallback_default")
    assert val_missing == "fallback_default"
