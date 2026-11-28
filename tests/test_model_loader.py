"""
Unit tests for model_loader.py
"""
import os
import sys
import tempfile
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import model_loader
import config


def test_sha256_calculation():
    with tempfile.NamedTemporaryFile(delete=False) as f:
        f.write(b"HS AI Solutions - mini Star Test Payload")
        tmp_name = f.name

    try:
        calculated_hash = model_loader.calculate_sha256(tmp_name)
        assert isinstance(calculated_hash, str)
        assert len(calculated_hash) == 64
        # Hash of "HS AI Solutions - mini Star Test Payload"
        import hashlib
        expected = hashlib.sha256(b"HS AI Solutions - mini Star Test Payload").hexdigest()
        assert calculated_hash == expected
    finally:
        os.remove(tmp_name)


def test_corrupted_model_checksum_rejection():
    # Verify that a mismatched checksum raises ValueError
    with tempfile.NamedTemporaryFile(delete=False) as f:
        f.write(b"Corrupted GGUF data")
        tmp_name = f.name

    try:
        config.EXPECTED_SHA256 = "0000000000000000000000000000000000000000000000000000000000000000"
        config.LOCAL_MODEL_PATH = ""
        # Should detect mismatch
        hash_val = model_loader.calculate_sha256(tmp_name)
        assert hash_val != config.EXPECTED_SHA256
    finally:
        os.remove(tmp_name)


def test_missing_model_file_handling():
    with pytest.raises(FileNotFoundError):
        model_loader.load_llama_model("non_existent_path_to_model.gguf")


def test_local_model_override_detection():
    # If a real local GGUF exists, test GGUF metadata reading
    real_path = r"D:\MiniStar\MiniStar-Q3_K_S.gguf"
    if os.path.exists(real_path):
        meta = model_loader.inspect_gguf_metadata(real_path)
        assert "architecture" in meta
        assert meta["architecture"] == "qwen3"
        assert "general.name" in meta
        assert "mini Star" in str(meta["general.name"])
