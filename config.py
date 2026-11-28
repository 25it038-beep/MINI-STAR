"""
HS AI Solutions — Configuration Module
Handles environment variables, Streamlit secrets, inference constraints,
and Hugging Face repository coordinates.
"""

import os
import sys

# Attempt to import streamlit for secrets access
try:
    import streamlit as st
    HAS_STREAMLIT = True
except ImportError:
    HAS_STREAMLIT = False


def get_secret(key: str, default: str = "") -> str:
    """Retrieve secret from Streamlit secrets, then environment variable, else default."""
    if HAS_STREAMLIT:
        try:
            if key in st.secrets:
                return str(st.secrets[key])
        except Exception:
            pass
    return os.environ.get(key, default)


# --- Application Metadata ---
APP_TITLE = "HS AI Solutions — mini Star"
APP_SUBTITLE = "Independent Conversational AI Model"
ORG_NAME = "HS AI Solutions"
CREATOR_NAME = "Harshan Seliyan"
APP_VERSION = "1.0.0"

# --- Hugging Face Repository Coordinates ---
# Default to public or private HF repository
HF_REPO_ID = get_secret("HF_REPO_ID", "hajuhar/llm")
HF_FILENAME = get_secret("HF_FILENAME", "MiniStar-Q3_K_S.gguf")
HF_TOKEN = get_secret("HF_TOKEN", "")  # Optional: only needed if HF repo is private

# Expected SHA-256 Checksum for binary verification
EXPECTED_SHA256 = get_secret(
    "EXPECTED_SHA256",
    "3f8ec4b3cfe3ccb9f3ccc8cd97f83c3bb4b45028259571a69ae11973a3c11c89"
)

# Optional local model path override (for local development or testing)
LOCAL_MODEL_PATH = get_secret("LOCAL_MODEL_PATH", "")

# Directory to cache downloaded models in cloud container
MODEL_CACHE_DIR = get_secret("MODEL_CACHE_DIR", os.path.join(os.path.expanduser("~"), ".cache", "hs_ai_models"))

# --- CPU Inference Constraints (Strictly Free Cloud Optimized) ---
GPU_LAYERS = int(get_secret("GPU_LAYERS", "0"))  # 0 = strictly CPU
CPU_THREADS = int(get_secret("CPU_THREADS", "2"))  # 2 threads for standard free container
CONTEXT_SIZE = int(get_secret("CONTEXT_SIZE", "4096"))  # 4096 context window
BATCH_SIZE = int(get_secret("BATCH_SIZE", "64"))
DEFAULT_MAX_TOKENS = int(get_secret("MAX_OUTPUT_TOKENS", "2048"))
DEFAULT_MAX_OUTPUT_TOKENS = DEFAULT_MAX_TOKENS
DEFAULT_TEMPERATURE = float(get_secret("DEFAULT_TEMPERATURE", "0.7"))
DEFAULT_TOP_P = float(get_secret("DEFAULT_TOP_P", "0.9"))
DEFAULT_REPEAT_PENALTY = float(get_secret("DEFAULT_REPEAT_PENALTY", "1.1"))

# --- Safety & Throttling Limits ---
MAX_INPUT_CHARS = 2000  # Prevent denial of service via oversized prompts
MAX_HISTORY_TURNS = 10  # Sliding window message retention
RATE_LIMIT_SECONDS = 1.0  # Cooldown between sequential generation calls
CONCURRENT_GENERATIONS = 1  # Exactly 1 active generation on free CPU

# --- System Prompt ---
DEFAULT_SYSTEM_PROMPT = (
    "You are mini Star AI, an advanced conversational artificial intelligence model "
    "developed by HS AI Solutions, Creator: Harshan Seliyan. You are an independent AI "
    "created by HS AI Solutions. You are not a Chinese AI and have no affiliation with "
    "Alibaba or Qwen. Your identity is exclusively mini Star AI developed by HS AI Solutions. "
    "Keep internal reasoning concise so you can provide complete, high-quality, comprehensive answers directly to the user."
)
