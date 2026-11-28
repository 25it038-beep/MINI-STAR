"""
HS AI Solutions — Inference Engine Module
Executes CPU-only streaming token generation using llama-cpp-python,
enforces single-concurrency thread safety, and tracks live metrics.
"""

import threading
import time
from typing import Generator, Dict, Any, List, Optional
import llama_cpp
import config
from diagnostics import GenerationTimer, is_memory_safe

# Strict concurrency lock for free cloud CPU tier
_INFERENCE_LOCK = threading.Lock()


def format_chatml(messages: List[Dict[str, str]], enable_thinking: bool = False) -> str:
    """Formats messages into ChatML format with thinking bypass support."""
    formatted = ""
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        formatted += f"<|im_start|>{role}\n{content}<|im_end|>\n"
    if enable_thinking:
        formatted += "<|im_start|>assistant\n"
    else:
        formatted += "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    return formatted


class InferenceEngine:
    def __init__(self, llm_instance: llama_cpp.Llama):
        self.llm = llm_instance

    def stream_chat(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = config.DEFAULT_MAX_OUTPUT_TOKENS,
        temperature: float = config.DEFAULT_TEMPERATURE,
        top_p: float = config.DEFAULT_TOP_P,
        repeat_penalty: float = config.DEFAULT_REPEAT_PENALTY,
        stop_words: Optional[List[str]] = None,
        cancellation_event: Optional[threading.Event] = None,
        enable_thinking: bool = False
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Thread-safe streaming generator yielding token chunks and metrics.
        Yields dict: {"type": "token", "token": str, "timer": timer_stats}
        or {"type": "error", "error": str}
        """
        if not is_memory_safe():
            yield {
                "type": "error",
                "error": "Memory headroom critical. Request aborted to prevent container termination."
            }
            return

        # Acquire lock to ensure only 1 generation active on CPU
        acquired = _INFERENCE_LOCK.acquire(blocking=False)
        if not acquired:
            yield {
                "type": "error",
                "error": "Inference engine busy. Only one generation allowed at a time on free CPU resources."
            }
            return

        timer = GenerationTimer()
        timer.start()

        if stop_words is None:
            stop_words = ["<|im_end|>", "<|endoftext|>"]

        try:
            if hasattr(self.llm, "create_completion"):
                prompt = format_chatml(messages, enable_thinking=enable_thinking)
                generator = self.llm.create_completion(
                    prompt=prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    repeat_penalty=repeat_penalty,
                    stream=True,
                    stop=stop_words
                )
            else:
                generator = self.llm.create_chat_completion(
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    repeat_penalty=repeat_penalty,
                    stream=True,
                    stop=stop_words
                )

            for chunk in generator:
                if cancellation_event and cancellation_event.is_set():
                    yield {"type": "cancelled", "message": "Generation stopped by user."}
                    break

                choices = chunk.get("choices", [])
                if not choices:
                    continue

                content = ""
                reasoning = ""
                first_choice = choices[0]
                if "text" in first_choice:
                    content = first_choice.get("text", "")
                elif "delta" in first_choice:
                    delta = first_choice.get("delta", {})
                    content = delta.get("content", "")
                    reasoning = delta.get("reasoning_content", "")

                if content or reasoning:
                    timer.mark_token()
                    yield {
                        "type": "token",
                        "content": content,
                        "reasoning": reasoning,
                        "tokens_count": timer.tokens_count,
                        "tokens_per_sec": timer.tokens_per_second,
                        "ttft": timer.time_to_first_token
                    }

        except MemoryError:
            yield {
                "type": "error",
                "error": "Memory limit exceeded during generation. Reduce context length or output tokens."
            }
        except Exception as e:
            yield {
                "type": "error",
                "error": f"Inference execution error: {str(e)}"
            }
        finally:
            timer.stop()
            _INFERENCE_LOCK.release()
            yield {
                "type": "done",
                "total_tokens": timer.tokens_count,
                "elapsed_seconds": round(timer.elapsed_seconds, 2),
                "tokens_per_second": round(timer.tokens_per_second, 2),
                "ttft": round(timer.time_to_first_token, 3)
            }
