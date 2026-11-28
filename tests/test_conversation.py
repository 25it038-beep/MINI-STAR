"""
Unit tests for conversation.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import conversation
import config


def test_estimate_tokens():
    text = "Hello world! This is a test."
    tokens = conversation.estimate_tokens(text)
    assert tokens > 0
    assert tokens <= len(text)
    assert conversation.estimate_tokens("") == 0


def test_sanitize_input():
    dirty_text = "Hello\x00\x08World!\nHow are you?"
    cleaned = conversation.sanitize_input(dirty_text)
    assert "\x00" not in cleaned
    assert "\x08" not in cleaned
    assert "Hello" in cleaned
    assert "World" in cleaned

    # Test length clamping
    long_text = "A" * 5000
    clamped = conversation.sanitize_input(long_text)
    assert len(clamped) <= config.MAX_INPUT_CHARS


def test_clean_response_text():
    raw_with_think = "<think>Let me reason about this carefully.</think>Hello, I am mini Star!"
    content, reasoning = conversation.clean_response_text(raw_with_think)
    assert content == "Hello, I am mini Star!"
    assert reasoning == "Let me reason about this carefully."

    raw_normal = "Direct response without think tags.<|im_end|>"
    content_norm, reasoning_norm = conversation.clean_response_text(raw_normal)
    assert content_norm == "Direct response without think tags."
    assert reasoning_norm == ""


def test_conversation_manager_multi_turn():
    cm = conversation.ConversationManager(max_context=1024)
    cm.add_user_message("Turn 1 user")
    cm.add_assistant_message("Turn 1 assistant")
    cm.add_user_message("Turn 2 user")

    messages = cm.get_messages_for_inference(max_output_tokens=256)
    assert len(messages) == 4  # system + 3 turns
    assert messages[0]["role"] == "system"
    assert messages[1]["content"] == "Turn 1 user"
    assert messages[2]["content"] == "Turn 1 assistant"
    assert messages[3]["content"] == "Turn 2 user"


def test_context_window_sliding_trimming():
    # Set a tiny context window to force trimming
    cm = conversation.ConversationManager(max_context=300)
    for i in range(10):
        cm.add_user_message(f"User message turn {i} with some extra padding text to consume tokens.")
        cm.add_assistant_message(f"Assistant message turn {i} with corresponding reply padding.")

    messages = cm.get_messages_for_inference(max_output_tokens=100)
    # System prompt MUST always be preserved
    assert messages[0]["role"] == "system"
    # Oldest turns should have been dropped to fit within 300 - 100 = 200 tokens
    assert len(messages) < 21
    # Latest turn must be present
    assert "turn 9" in messages[-1]["content"]
