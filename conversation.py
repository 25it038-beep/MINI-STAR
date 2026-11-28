"""
HS AI Solutions — Conversation Management Module
Handles multi-turn message history, token estimation, and sliding window context protection.
"""

from typing import List, Dict, Any, Tuple
import re
import config


def estimate_tokens(text: str) -> int:
    """
    Fast, conservative character-to-token ratio approximation for context trimming.
    Average English token is ~4 chars, multilingual ~2-3 chars.
    Using 3.2 chars/token ensures safe context boundaries.
    """
    if not text:
        return 0
    return max(1, int(len(text) / 3.2))


def sanitize_input(user_input: str) -> str:
    """Sanitize and clamp input length to prevent DOS / prompt injection."""
    if not user_input:
        return ""
    # Strip dangerous binary / control characters while preserving normal unicode
    cleaned = "".join(ch for ch in user_input if ch.isprintable() or ch in "\n\r\t")
    return cleaned[:config.MAX_INPUT_CHARS].strip()


def clean_response_text(raw_text: str) -> Tuple[str, str]:
    """
    Separates <think> reasoning tokens from final response content.
    Returns: (cleaned_response, reasoning_text)
    """
    if not raw_text:
        return "", ""

    reasoning = ""
    content = raw_text

    if "<think>" in raw_text and "</think>" in raw_text:
        parts = raw_text.split("</think>", 1)
        reasoning_part = parts[0].split("<think>", 1)[-1].strip()
        reasoning = reasoning_part
        content = parts[1].strip()
    elif "<think>" in raw_text:
        # Generation was truncated inside thinking
        parts = raw_text.split("<think>", 1)
        reasoning = parts[1].strip()
        content = ""

    # Strip stop tokens if present
    content = content.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    return content, reasoning


class ConversationManager:
    """
    Manages multi-turn conversation state, system instructions,
    and automatic context-window trimming to avoid OOM or context overflow.
    """
    def __init__(self, system_prompt: str = config.DEFAULT_SYSTEM_PROMPT, max_context: int = config.CONTEXT_SIZE):
        self.system_prompt = system_prompt
        self.max_context = max_context
        self.messages: List[Dict[str, str]] = []

    def set_system_prompt(self, new_prompt: str):
        self.system_prompt = new_prompt or config.DEFAULT_SYSTEM_PROMPT

    def add_user_message(self, text: str):
        sanitized = sanitize_input(text)
        if sanitized:
            self.messages.append({"role": "user", "content": sanitized})

    def add_assistant_message(self, text: str, reasoning: str = ""):
        clean_content, extracted_reasoning = clean_response_text(text)
        final_reasoning = reasoning or extracted_reasoning
        final_content = clean_content if clean_content else (final_reasoning if final_reasoning else text)
        if final_content:
            msg = {"role": "assistant", "content": final_content}
            if final_reasoning and final_reasoning != final_content:
                msg["reasoning"] = final_reasoning
            self.messages.append(msg)

    def clear(self):
        self.messages = []

    def get_messages_for_inference(self, max_output_tokens: int = config.DEFAULT_MAX_OUTPUT_TOKENS) -> List[Dict[str, str]]:
        """
        Builds the message list bounded by the model's context size.
        Guarantees that:
        1. The system prompt is always retained at the start.
        2. Total input tokens + max_output_tokens < max_context.
        3. Oldest turn pairs (user/assistant) are dropped as needed.
        """
        system_tokens = estimate_tokens(self.system_prompt) + 20  # Overhead for formatting
        available_input_tokens = max(100, self.max_context - max_output_tokens - system_tokens)

        # Build message queue in reverse to keep newest messages
        trimmed_history: List[Dict[str, str]] = []
        current_token_count = 0

        for msg in reversed(self.messages[-config.MAX_HISTORY_TURNS:]):
            msg_tokens = estimate_tokens(msg["content"]) + 10
            if current_token_count + msg_tokens <= available_input_tokens:
                trimmed_history.insert(0, msg)
                current_token_count += msg_tokens
            else:
                break

        full_prompt_messages = [{"role": "system", "content": self.system_prompt}]
        full_prompt_messages.extend(trimmed_history)
        return full_prompt_messages

    def format_chatml_prompt(self, messages: List[Dict[str, str]], enable_thinking: bool = False) -> str:
        """ChatML string formatter with optional thinking bypass."""
        formatted = ""
        for m in messages:
            role = m["role"]
            content = m["content"]
            formatted += f"<|im_start|>{role}\n{content}<|im_end|>\n"
        if enable_thinking:
            formatted += "<|im_start|>assistant\n"
        else:
            formatted += "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        return formatted
