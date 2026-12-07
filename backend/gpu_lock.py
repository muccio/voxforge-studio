import threading
from typing import Callable, List

# Shared lock to prevent simultaneous MLX Metal (TTS) and PyTorch MPS (Resemble Enhance) execution
gpu_lock = threading.RLock()

_before_mps_callbacks: List[Callable[[], None]] = []


def register_before_mps_callback(cb: Callable[[], None]) -> None:
    if cb not in _before_mps_callbacks:
        _before_mps_callbacks.append(cb)


def prepare_for_mps() -> None:
    """Unload MLX TTS models before PyTorch MPS stages run."""
    for cb in list(_before_mps_callbacks):
        try:
            cb()
        except Exception:
            pass
