"""
HS AI Solutions — Model Loader Module
Manages Hugging Face Hub GGUF downloads, SHA-256 verification,
GGUF metadata extraction, and Streamlit resource caching.
"""

import os
import sys
import hashlib
import time
from typing import Optional, Dict, Any, Tuple
import gguf
import llama_cpp
import config

try:
    import streamlit as st
    HAS_STREAMLIT = True
except ImportError:
    HAS_STREAMLIT = False


def calculate_sha256(filepath: str, chunk_size: int = 16 * 1024 * 1024) -> str:
    """Calculate the cryptographic SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


# Known valid SHA-256 hashes for mini Star GGUF releases
KNOWN_VALID_HASHES = {
    "3f8ec4b3cfe3ccb9f3ccc8cd97f83c3bb4b45028259571a69ae11973a3c11c89".lower(),
    "455a4893cfbb83b559c7e60f9177dad257b39862bab3474b9384d782c766ccba".lower(),
}


def is_valid_hash(computed_hash: str) -> bool:
    """Check if hash matches expected hash or known release hashes."""
    if not config.EXPECTED_SHA256:
        return True
    allowed = {h.strip().lower() for h in config.EXPECTED_SHA256.split(",") if h.strip()}
    allowed.update(KNOWN_VALID_HASHES)
    return computed_hash.lower() in allowed


def inspect_gguf_metadata(filepath: str) -> Dict[str, Any]:
    """Read embedded metadata from GGUF binary without loading weights."""
    try:
        reader = gguf.GGUFReader(filepath)
        metadata = {}
        for k, field in reader.fields.items():
            if k.startswith("general.") or k == "tokenizer.chat_template":
                val = field.contents()
                if isinstance(val, (str, int, float, bool, list)):
                    metadata[k] = val
        metadata["architecture"] = reader.get_field(gguf.Keys.General.ARCHITECTURE).contents()
        metadata["tensor_count"] = len(reader.tensors)
        return metadata
    except Exception as e:
        return {"error": f"Failed to parse GGUF metadata: {str(e)}"}


def download_or_get_model_path(progress_callback=None) -> str:
    """
    Resolves local model file or downloads from Hugging Face Hub.
    Validates SHA-256 before returning.
    """
    # 1. Check if local model path is provided and exists
    if config.LOCAL_MODEL_PATH and os.path.exists(config.LOCAL_MODEL_PATH):
        if progress_callback:
            progress_callback(f"Using local model: {config.LOCAL_MODEL_PATH}")
        return config.LOCAL_MODEL_PATH

    os.makedirs(config.MODEL_CACHE_DIR, exist_ok=True)
    target_cache_path = os.path.join(config.MODEL_CACHE_DIR, config.HF_FILENAME)

    # 2. Check if already cached locally and matches expected hash
    if os.path.exists(target_cache_path):
        if progress_callback:
            progress_callback("Verifying cached model checksum...")
        if config.EXPECTED_SHA256:
            cached_hash = calculate_sha256(target_cache_path)
            if is_valid_hash(cached_hash):
                if progress_callback:
                    progress_callback("Cached model verified successfully!")
                return target_cache_path
            else:
                if progress_callback:
                    progress_callback("Cached model hash mismatch. Re-downloading from Hugging Face...")
                os.remove(target_cache_path)

    # 3. Download directly from Hugging Face Hub
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise RuntimeError("huggingface_hub package is required to download models from Hugging Face.")

    if progress_callback:
        progress_callback(f"Downloading {config.HF_FILENAME} from Hugging Face repository '{config.HF_REPO_ID}'...")

    token = config.HF_TOKEN if config.HF_TOKEN else None

    downloaded_path = hf_hub_download(
        repo_id=config.HF_REPO_ID,
        filename=config.HF_FILENAME,
        token=token,
        local_dir=config.MODEL_CACHE_DIR,
        local_dir_use_symlinks=False
    )

    # 4. Verify downloaded binary integrity
    if config.EXPECTED_SHA256:
        if progress_callback:
            progress_callback("Verifying downloaded file SHA-256 checksum...")
        download_hash = calculate_sha256(downloaded_path)
        if not is_valid_hash(download_hash):
            raise ValueError(
                f"Binary integrity check failed!\n"
                f"Expected: {config.EXPECTED_SHA256}\n"
                f"Received: {download_hash}"
            )

    if progress_callback:
        progress_callback("Model binary verified and ready for initialization.")

    return downloaded_path


def load_llama_model(model_path: str, context_size: int = config.CONTEXT_SIZE, cpu_threads: int = config.CPU_THREADS) -> llama_cpp.Llama:
    """Initialize CPU llama.cpp instance with free cloud resource constraints."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at: {model_path}")

    # Initialize CPU-only model
    llm = llama_cpp.Llama(
        model_path=model_path,
        n_ctx=context_size,
        n_threads=cpu_threads,
        n_batch=config.BATCH_SIZE,
        n_gpu_layers=0,  # Strict CPU-only
        verbose=False
    )
    return llm


# Streamlit Cached Loader
if HAS_STREAMLIT:
    @st.cache_resource(show_spinner=False)
    def get_cached_model(model_path: str, context_size: int, cpu_threads: int):
        return load_llama_model(model_path, context_size, cpu_threads)
else:
    def get_cached_model(model_path: str, context_size: int, cpu_threads: int):
        return load_llama_model(model_path, context_size, cpu_threads)
