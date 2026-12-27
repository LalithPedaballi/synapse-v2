"""Local accelerator, cache and memory policy."""
import os
import resource
import subprocess
import sys

import torch


def system_memory():
    try:
        if sys.platform == "darwin":
            return int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True))
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0


def device():
    available = [name for name, supported in (
        ("cuda", torch.cuda.is_available()), ("mps", torch.backends.mps.is_available())
    ) if supported]
    override = os.environ.get("SYNAPSE_DEVICE", "auto")
    return (available or ["cpu"])[0] if override == "auto" else override if override in available else "cpu"


def preferred_model():
    override = os.environ.get("SYNAPSE_MODEL")
    if override in {"gpt2", "qwen"}:
        return override
    selected = device()
    gib = 1024 ** 3
    if selected == "cuda":
        return "qwen" if torch.cuda.mem_get_info()[0] >= 5 * gib else "gpt2"
    return "qwen" if system_memory() >= (12 if selected == "mps" else 24) * gib else "gpt2"


def memory_usage(selected):
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != "darwin":
        peak *= 1024
    if selected == "mps":
        allocated = torch.mps.current_allocated_memory()
    elif selected == "cuda":
        allocated = torch.cuda.memory_allocated()
    else:
        allocated = None
    return {"peakRss": peak, "acceleratorAllocated": allocated}


def clear_cache(selected):
    if selected == "mps":
        torch.mps.empty_cache()
    elif selected == "cuda":
        torch.cuda.empty_cache()
