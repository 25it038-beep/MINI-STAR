"""
HS AI Solutions — System Diagnostics Module
Monitors memory, CPU load, and model metrics for free cloud CPU environments.
"""

import os
import psutil
import time
from typing import Dict, Any

try:
    import streamlit as st
except ImportError:
    st = None


def get_system_metrics() -> Dict[str, Any]:
    """Capture current process and system-wide resource metrics."""
    process = psutil.Process(os.getpid())
    process_memory_mb = process.memory_info().rss / (1024 * 1024)
    virtual_mem = psutil.virtual_memory()
    
    return {
        "process_ram_mb": round(process_memory_mb, 2),
        "total_ram_mb": round(virtual_mem.total / (1024 * 1024), 2),
        "available_ram_mb": round(virtual_mem.available / (1024 * 1024), 2),
        "ram_percent": virtual_mem.percent,
        "cpu_percent": psutil.cpu_percent(interval=None),
        "cpu_count_logical": psutil.cpu_count(logical=True) or 2,
        "cpu_count_physical": psutil.cpu_count(logical=False) or 1
    }


def is_memory_safe(threshold_percent: float = 90.0, min_available_mb: float = 250.0) -> bool:
    """Check if the system has adequate memory remaining to avoid OOM crash."""
    vm = psutil.virtual_memory()
    available_mb = vm.available / (1024 * 1024)
    if vm.percent > threshold_percent or available_mb < min_available_mb:
        return False
    return True


class GenerationTimer:
    """Context manager to measure latency and generation speed."""
    def __init__(self):
        self.start_time = 0.0
        self.end_time = 0.0
        self.first_token_time = None
        self.tokens_count = 0

    def start(self):
        self.start_time = time.time()
        self.tokens_count = 0
        self.first_token_time = None

    def mark_token(self):
        if self.tokens_count == 0:
            self.first_token_time = time.time() - self.start_time
        self.tokens_count += 1

    def stop(self):
        self.end_time = time.time()

    @property
    def elapsed_seconds(self) -> float:
        return max(0.001, (self.end_time or time.time()) - self.start_time)

    @property
    def tokens_per_second(self) -> float:
        return self.tokens_count / self.elapsed_seconds if self.tokens_count > 0 else 0.0

    @property
    def time_to_first_token(self) -> float:
        return self.first_token_time or 0.0
