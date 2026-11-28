"""
Unit tests for inference.py and diagnostics.py
Includes Mock LLM test and optional Real GGUF inference test.
"""
import os
import sys
import threading
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import inference
import diagnostics
import config


class MockLlama:
    """Mock llama.cpp instance for fast automated testing without heavy weights."""
    def __init__(self):
        pass

    def create_completion(self, prompt, max_tokens=64, stream=True, **kwargs):
        tokens = ["Hello", "!", " I", " am", " mini", " Star", " AI", " from", " HS", " AI", " Solutions", "."]
        for t in tokens:
            yield {
                "choices": [{
                    "text": t,
                    "finish_reason": None
                }]
            }

    def create_chat_completion(self, messages, max_tokens=64, stream=True, **kwargs):
        tokens = ["Hello", "!", " I", " am", " mini", " Star", " AI", " from", " HS", " AI", " Solutions", "."]
        for t in tokens:
            yield {
                "choices": [{
                    "delta": {"content": t, "reasoning_content": ""},
                    "finish_reason": None
                }]
            }


def test_diagnostics_metrics():
    metrics = diagnostics.get_system_metrics()
    assert "process_ram_mb" in metrics
    assert "ram_percent" in metrics
    assert "cpu_percent" in metrics
    assert metrics["process_ram_mb"] > 0
    assert diagnostics.is_memory_safe() is True


def test_mock_streaming_inference():
    mock_llm = MockLlama()
    engine = inference.InferenceEngine(mock_llm)

    chunks = list(engine.stream_chat(
        messages=[{"role": "user", "content": "Hi"}],
        max_tokens=64
    ))

    # Verify stream output structure
    token_chunks = [c for c in chunks if c["type"] == "token"]
    done_chunks = [c for c in chunks if c["type"] == "done"]

    assert len(token_chunks) > 0
    assert len(done_chunks) == 1
    
    full_text = "".join(c["content"] for c in token_chunks)
    assert "mini Star AI from HS AI Solutions" in full_text
    assert done_chunks[0]["total_tokens"] == len(token_chunks)


def test_cancellation_event():
    mock_llm = MockLlama()
    engine = inference.InferenceEngine(mock_llm)

    cancel_event = threading.Event()
    cancel_event.set()  # Cancel immediately

    chunks = list(engine.stream_chat(
        messages=[{"role": "user", "content": "Hi"}],
        max_tokens=64,
        cancellation_event=cancel_event
    ))

    cancelled_chunks = [c for c in chunks if c["type"] == "cancelled"]
    assert len(cancelled_chunks) == 1


def test_real_gguf_inference():
    """Real inference test using the local 870 MB GGUF model if present."""
    real_model_path = r"D:\MiniStar\MiniStar-Q3_K_S.gguf"
    if not os.path.exists(real_model_path):
        pytest.skip(f"Model file not found at {real_model_path}")

    import llama_cpp
    llm = llama_cpp.Llama(
        model_path=real_model_path,
        n_ctx=512,
        n_threads=2,
        n_batch=64,
        n_gpu_layers=0,
        verbose=False
    )
    engine = inference.InferenceEngine(llm)
    
    chunks = list(engine.stream_chat(
        messages=[
            {"role": "system", "content": config.DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": "State your name and organization."}
        ],
        max_tokens=64
    ))

    token_chunks = [c for c in chunks if c["type"] == "token"]
    full_output = "".join(c.get("content", "") + c.get("reasoning", "") for c in token_chunks)
    
    assert len(token_chunks) > 0
    assert ("mini Star" in full_output or "HS AI Solutions" in full_output or "Star" in full_output)
